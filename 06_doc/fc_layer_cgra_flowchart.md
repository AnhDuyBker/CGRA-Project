# FC Layer CGRA Execution Flowchart

**Silicon-validated on Haoyue board (XC7Z020, 50 MHz)**

This document shows the complete execution flow from the moment ARM hands off activation data through every DMA transfer, CU run, and pipeline stage, ending with the final predicted digit.

---

## Overview: Three Distinct Phases

```
┌──────────────┐    ┌──────────────────────────────────┐    ┌──────────────┐
│  BOOT-TIME   │    │        PER-INFERENCE              │    │  ARM POST-   │
│  SETUP       │    │  ┌──────────┐  ┌───────────────┐ │    │  PROCESSING  │
│              │    │  │ FC1      │  │ FC2           │ │    │              │
│ Build SG-DMA │    │  │ 16 groups│  │ 3 groups      │ │    │ Bias + ReLU  │
│ descriptor   │───>│  │ 400→64   │─>│ 64→10         │ │───>│ Argmax       │
│ tables       │    │  │ outputs  │  │ outputs       │ │    │ → digit 0-9  │
│              │    │  └──────────┘  └───────────────┘ │    │              │
└──────────────┘    └──────────────────────────────────┘    └──────────────┘
       once                    every inference                   every inference
```

---

## Flowchart 1: Boot-Time Setup

```mermaid
flowchart TD
    START(["Power-on / Program FPGA"])
    START --> A

    A["cnn_fc1_build_chains(FC1_W_DDR)\ncnn_fc2_build_chains(FC2_W_DDR)"]
    A --> B

    B["Allocate descriptor tables in DDR\nFC1: 0x00114000  size=0x720 bytes\nFC2: 0x00115000  size=0x3E0 bytes"]
    B --> C

    subgraph OPWORDS["Opword Area (+0x00, 32 bytes)"]
        C["Write 8 uint32 words to DDR:\nacc_clr_HI / acc_clr_LO\nmac_HI     / mac_LO\np0_rf_HI   / p0_rf_LO\np0_we_HI   / p0_we_LO"]
    end

    C --> D

    subgraph BUILD_DESCS["Build SG-DMA Descriptor Tables in DDR"]
        D["acc_clr_chain  (+0x020): 8 descs\nfor each col=0 PE in {0,4,8,12}:\n  desc_HI: src=opword_area+0  dst=CFG_PE[pe] slot0 HI\n  desc_LO: src=opword_area+4  dst=CFG_PE[pe] slot0 LO\n  dst bits: 0x20000000 | pe<<7 | 0<<3 | 0 (HI)\n           0x20000000 | pe<<7 | 0<<3 | 4 (LO)"]

        D --> E["mac_restore_chain (+0xA0): 8 descs\nSame layout but src points to mac_HI/mac_LO\nPrograms slot0 of PE[0,4,8,12] → OP_MAC"]

        E --> F["readout_chain (+0x120): 8 descs\nSame layout, src points to p0_rf_HI/LO\nPrograms slot0 of PE[0,4,8,12] → OP_PASS0(SRC_RF,East)"]

        F --> G["init_chain (+0x1A0): 24 descs\n12 col=1,2,3 PEs × 2 beats each\nFor each PE in {1,2,3,5,6,7,9,10,11,13,14,15}:\n  ALL 16 slots → OP_PASS0(SRC_W, East)\n  slot0 write triggers slot-0 broadcaster:\n  same 64-bit word replayed to slots 1..15\n  over next 15 clock cycles automatically"]

        G --> H["spm_chains[g=0..15] (+0x320): 4 descs × 16 groups\nPer group g, 4 chained descriptors:\n  desc0: src=W[g*4+0][0]  dst=SPM_PE0   size=1600\n  desc1: src=W[g*4+1][0]  dst=SPM_PE4   size=1600\n  desc2: src=W[g*4+2][0]  dst=SPM_PE8   size=1600\n  desc3: src=W[g*4+3][0]  dst=SPM_PE12  size=1600  next=NULL"]
    end

    H --> I["Execute init_chain via SG-DMA\ncgra_sg_dma_start(base+0x1A0)\ncgra_sg_dma_wait(5000000)"]
    I --> I1{{"DMA routes 24 config beats\nto 12 PEs (col=1,2,3)\nEach slot0 write → broadcaster\nfills all 16 slots identically"}}
    I1 --> J["Execute mac_restore_chain\ncgra_sg_dma_start(base+0xA0)\ncgra_sg_dma_wait(5000000)"]
    J --> J1{{"8 DMA beats\nPE[0,4,8,12] slot0 = MAC opcode\nSlot-0 broadcaster fills slots 1..15\nAll 16 config slots = MAC"}}
    J1 --> K(["Boot complete\nAll 16 PE config BRAMs programmed\nCol 1-3: PASS0 SRC_W East\nCol 0: MAC SRC_W SRC_SPM"])
```

---

## Flowchart 2: DMA Engine Internals

This sub-flow applies every time `cgra_dma()` or `cgra_sg_dma_start()` is called.

```mermaid
flowchart TD
    DMA_START(["DMA_CTRL[0]=1 written\nby ARM via APB"])
    DMA_START --> PARSE

    PARSE["Parse destination address\nexamine bits[31:28] of DMA_DST"]
    PARSE --> ROUTE

    ROUTE{{"DMA_DST prefix?"}}
    ROUTE -->|"0x1x or bit31=1\n→ DST_TILE"| TILE_PATH
    ROUTE -->|"0x2x\n→ DST_CONFIG"| CFG_PATH
    ROUTE -->|"0x4x\n→ DST_SPM"| SPM_PATH
    ROUTE -->|"0x0x\n→ DST_AXI"| AXI_PATH

    subgraph AXI_READ["AXI4 Read Path (all destination types)"]
        AXI_READ_START["AXI4 Master issues AR channel\nARADDR = DMA_SRC\nARLEN = min(127, words_left-1)\nARSIZE = 2 (4 bytes)\nARBURST = INCR"]
        AXI_READ_START --> CLAMP["4 KB page clamp:\nif ARADDR+burst crosses 4 KB boundary\n→ shorten ARLEN to stay in page"]
        CLAMP --> R_DATA["R channel: receive beats\nStore to 32-word FIFO\nBack-pressure: stall AR if FIFO full"]
        R_DATA --> REPEAT{{"More words to read?"}}
        REPEAT -->|Yes| AXI_READ_START
        REPEAT -->|No| FIFO_READY
        FIFO_READY(["FIFO holds next burst\nready for write path"])
    end

    TILE_PATH --> AXI_READ_START
    CFG_PATH  --> AXI_READ_START
    SPM_PATH  --> AXI_READ_START
    AXI_PATH  --> AXI_READ_START

    FIFO_READY --> WRITE_DISPATCH

    WRITE_DISPATCH{{"Destination type?"}}

    WRITE_DISPATCH -->|DST_TILE| TILE_WRITE
    WRITE_DISPATCH -->|DST_CONFIG| CFG_WRITE
    WRITE_DISPATCH -->|DST_SPM| SPM_WRITE
    WRITE_DISPATCH -->|DST_AXI| AXI_WRITE

    subgraph TILE_WRITE_BLOCK["Tile Write"]
        TILE_WRITE["Pop word from FIFO\nCheck DMA_DST bit31 = broadcast?"]
        TILE_WRITE --> BCAST_Q{{"broadcast flag?"}}
        BCAST_Q -->|"Yes (CGRA_TILE_BCAST)"| BCAST["Write same word to ALL 4 banks\nbank0[cnt] = bank1[cnt] =\nbank2[cnt] = bank3[cnt] = word\n4 write cycles per word"]
        BCAST_Q -->|"No: single bank"| SINGLE_BANK["bank_id = DMA_DST[13:12]\nbank_id[cnt] = word\n1 write cycle"]
        BCAST --> CNT_INC["cnt++"]
        SINGLE_BANK --> CNT_INC
    end

    subgraph CFG_WRITE_BLOCK["Config BRAM Write (double-pump)"]
        CFG_WRITE["Pop word from FIFO\nDMA_DST format:\n0x20000000 | pe_id<<7 | slot<<3 | beat_sel"]
        CFG_WRITE --> BEAT_Q{{"addr[2] (beat_sel)?"}}
        BEAT_Q -->|"0 = HI beat"| HI_LATCH["config_high_reg ← word\nconfig_high_loaded ← 1"]
        BEAT_Q -->|"1 = LO beat"| LO_COMMIT["config_full_word =\n{config_high_reg, word}\nconfig_commit_en ← 1"]
        LO_COMMIT --> BCAST_Q2{{"slot == 0?"}}
        BCAST_Q2 -->|Yes| BROADCASTER["Slot-0 broadcaster activates\nReplays full 64-bit word\nto slots 1..15 over 15 cycles\n(auto, no extra DMAs needed)"]
        BCAST_Q2 -->|No| DIRECT_WRITE["Write config_full_word directly\nto cfg_bram[pe_id][slot]"]
    end

    subgraph SPM_WRITE_BLOCK["SPM Write"]
        SPM_WRITE["Pop word from FIFO\nDMA_DST format:\n0x40000000 | pe_id<<12 | word_idx<<2"]
        SPM_WRITE --> SPM_ROUTE["pe_id = DMA_DST[15:12]\nword_idx = DMA_DST[11:2]\ndma_spm_we[pe_id] ← 1\nPE[pe_id].spm[word_idx] ← data"]
    end

    subgraph AXI_WRITE_BLOCK["AXI Write (DDR→DDR, not used for FC)"]
        AXI_WRITE["AW + W channels\nStandard AXI4 burst write"]
    end

    CNT_INC --> MORE_Q{{"More words?"}}
    DIRECT_WRITE --> MORE_Q
    BROADCASTER --> MORE_Q
    SPM_ROUTE --> MORE_Q
    AXI_WRITE --> MORE_Q

    MORE_Q -->|Yes| FIFO_READY
    MORE_Q -->|No| DMA_DONE["IRQ_STATUS[0]=1 (DMA Done)\nirq pulse → ARM GIC"]
```

---

## Flowchart 3: Per-Inference FC1 Execution (16 Groups)

```mermaid
flowchart TD
    INF_START(["Per-Inference FC1 Start\nInput: 400 INT32 activations\nat DDR 0x00220000"])

    INF_START --> TILE_PRE

    subgraph TILE_PRELOAD["Phase 1: Activation Preload (once per inference)"]
        TILE_PRE["cgra_dma(act_ddr, CGRA_TILE_BCAST, 1600)\nDMA_SRC=0x00220000\nDMA_DST=0x90000000 (TILE + broadcast)\nDMA_SIZE=1600"]
        TILE_PRE --> TP_DMA{{"DMA engine:\n400 AXI read beats\n→ tile broadcast write\n1600 write cycles"}}
        TP_DMA --> TP_DONE["Tile banks 0,1,2,3 each hold\nx[0..399] (identical copies)\nReady for all 16 group runs"]
    end

    TP_DONE --> GROUP_LOOP

    GROUP_LOOP["g = 0"]
    GROUP_LOOP --> GROUP_CHECK{{"g < 16?"}}
    GROUP_CHECK -->|No, g=16| FC1_DONE

    GROUP_CHECK -->|Yes| SPM_STEP

    subgraph PER_GROUP["Per-Group Execution (g = 0..15, computing neurons g*4 to g*4+3)"]

        subgraph STEP1["Step 1 — SPM Weight Preload"]
            SPM_STEP["SG-DMA chain at\n0x00114000 + 0x320 + g×64\n4 chained descriptors"]
            SPM_STEP --> SPM_D0["Desc 0: src=W[g*4+0][0..399]\ndst=CGRA_SPM_PE_ADDR(0,0)\nsize=1600  next→Desc1\nDMA: 400 AXI reads → PE[0].spm[0..399]"]
            SPM_D0 --> SPM_D1["Desc 1: src=W[g*4+1][0..399]\ndst=CGRA_SPM_PE_ADDR(4,0)\nsize=1600  next→Desc2\nDMA: PE[4].spm[0..399]"]
            SPM_D1 --> SPM_D2["Desc 2: src=W[g*4+2][0..399]\ndst=CGRA_SPM_PE_ADDR(8,0)\nsize=1600  next→Desc3\nDMA: PE[8].spm[0..399]"]
            SPM_D2 --> SPM_D3["Desc 3: src=W[g*4+3][0..399]\ndst=CGRA_SPM_PE_ADDR(12,0)\nsize=1600  next=NULL\nDMA: PE[12].spm[0..399]"]
            SPM_D3 --> SPM_DONE["cgra_sg_dma_wait()\nPE[0,4,8,12].spm loaded\nwith 4 neurons' weights"]
        end

        SPM_DONE --> STEP2

        subgraph STEP2["Step 2 — Accumulator Clear"]
            STEP2["acc_clr_chain (8 DMA beats)\nPrograms PE[0,4,8,12] slot0 → ACC_CLR\nSlot-0 broadcaster fills slots 1..15\n(all 16 slots = ACC_CLR)"]
            STEP2 --> CLR_CSR["APB: CU_PC_END = 2\nAPB: CU_CTRL[0] = 1\nCU: IDLE → RUN"]
            CLR_CSR --> CLR_CYCS["Cycle 1: pe_enable=0, stall=1 (lag)\nCycle 2: pc=0, ACC_CLR decode\nCycle 3: pc=1, _r stage\nCycle 4: pc=2, accumulator ← 0\npc=cu_pc_end=2 → array_done\nCU: RUN → FINISH → IDLE"]
            CLR_CYCS --> CLR_DONE["accumulators = 0\nin PE[0,4,8,12]"]
        end

        CLR_DONE --> STEP3

        subgraph STEP3["Step 3 — MAC Kernel Restore"]
            STEP3["mac_restore_chain (8 DMA beats)\nPrograms PE[0,4,8,12] slot0 → MAC\nSlot-0 broadcaster fills slots 1..15\nAll 16 slots = MAC(SRC_W, SRC_SPM, route=0)"]
        end

        STEP3 --> STEP4

        subgraph STEP4["Step 4 — MAC Loop (Main Compute)"]
            STEP4["APB CSR setup:\nLOOP_START=0   LOOP_END=15\nLOOP_COUNT=24  CU_PC_END=15\nTILE_AUTO_INC=1  SPM_AUTO_INC=1\nAPB: CU_CTRL[0]=1  CU: IDLE→RUN"]

            STEP4 --> INIT_STATE["Initial state:\ntile_base_offset=0\nspm_iter_cnt=0\naccumulator=0 (cleared above)"]

            INIT_STATE --> PASS_LOOP

            PASS_LOOP["Pass 0..24\ntile_base_offset = pass_num\nspm_iter_cnt = pass_num × 16"]

            PASS_LOOP --> PC_LOOP

            PC_LOOP["pc = 0..15"]
            PC_LOOP --> ADDR_CALC

            ADDR_CALC["Tile addr:\nnext_context_pc = pc+1\nbank_addr = {tile_base_offset[6:0], next_context_pc}\n(1-cycle BRAM prefetch)\nActual data arriving: x[pass*16 + pc]\n\nSPM addr:\nspm_addr = 0 + spm_iter_cnt + context_pc\n= pass*16 + pc\nData: W[n][pass*16 + pc]"]

            ADDR_CALC --> STAGE1["Stage 1 — Decode (at pc=N)\nop_code  = config[N][5:0]  = OP_MAC\nsrc0_sel = SRC_W → operand0 = tile_data = x[pass*16+N]\nsrc1_sel = SRC_SPM → operand1 = W[n][pass*16+N]\nroute_mask = 0 (no east output)\n→ latch operand0_r, operand1_r at posedge"]

            STAGE1 --> STAGE2["Stage 2 — Multiply (at pc=N+1)\nmult_full = operand0_r × operand1_r  (DSP48, 64-bit)\nmult_ext  = sign-extend/saturate to 40 bits\n→ latch mult_ext_r2 at posedge"]

            STAGE2 --> STAGE3["Stage 3 — Accumulate (at pc=N+2)\nmac_sum_temp = accumulator + mult_ext_r2  (41-bit)\nmac_sum      = saturate(mac_sum_temp, 40-bit)\nmac_result_sat = saturate(mac_sum, 32-bit)\n→ at posedge:\n   accumulator ← mac_sum\n   rf_mem[0]   ← mac_result_sat\n   alu_result  ← mac_result_sat"]

            STAGE3 --> PC_END_Q{{"pc == 15?"}}

            PC_END_Q -->|No, pc++| PC_LOOP

            PC_END_Q -->|"Yes: check loop"| LOOP_Q{{"loop_count > 0?"}}

            LOOP_Q -->|Yes: wrap| LOOP_WRAP["loop_wrap_o pulse:\n  pc → 0 (jump to LOOP_START)\n  loop_count--\n  tile_base_offset++ (next 16-word window)\n  spm_iter_cnt += 16 (in cgra_pe.sv)\n\nPipeline NOT flushed:\n  _r, _r2 carry P14, P15 forward\n  They land at acc at pc=0,1 of next pass\n  → zero wasted cycles at boundary"]
            LOOP_WRAP --> PASS_LOOP

            LOOP_Q -->|"No: loops_done=1"| ARRAY_DONE["loops_done=1, pc=15=cu_pc_end\narray_done fires combinationally\nglobal_stall → 1 at this posedge\n\nLAST POSEDGE captures:\n  acc += P[pass24, pc=13]  ✓\n  P[pass24, pc=14] and P[pass24, pc=15]\n  cannot propagate (stall blocks next 2)\n  → 2/400 products lost, <0.5% error"]

            ARRAY_DONE --> MAC_DONE["CU: RUN → FINISH → IDLE\naccumulator holds final 40-bit dot-product\nRF[0] = mac_result_sat = 32-bit saturated result\nAPB: TILE_AUTO_INC=0  SPM_AUTO_INC=0"]
        end

        MAC_DONE --> STEP5

        subgraph STEP5["Step 5 — Result Readout"]
            STEP5["readout_chain (8 DMA beats)\nPrograms PE[0,4,8,12] slot0\n→ PASS0(SRC_RF, route=East)\nSlot-0 broadcaster fills slots 1..15"]

            STEP5 --> RDO_CSR["APB: CU_PC_END=15\nAPB: CU_CTRL[0]=1\nCU: IDLE→RUN"]

            RDO_CSR --> RDO_CHAIN["PASS0 4-PE propagation chain\n(all 4 rows in parallel):\n\nPE[col=0]: src=RF[0]=final_dot_product\n  Stage1(pc=N): decode, mux RF[0]\n  Stage3(pc=N+2): alu_result=final_dp → broadcast east\n\nPE[col=1]: src=SRC_W\n  Stage1(pc=N+3): operand0=PE[0].alu_result_r\n  Stage3(pc=N+5): alu_result=final_dp → east\n\nPE[col=2]: src=SRC_W\n  Stage3(pc=N+8): alu_result=final_dp → east\n\nPE[col=3]: src=SRC_W\n  Stage3(pc=N+11): alu_result=final_dp\n  edge_out_e[row] = final_dp\n  → pushed into Result FIFO"]

            RDO_CHAIN --> FIFO_PUSH["Result FIFO captures:\nresult_push_data[0..3] = edge_out_e[0..3]\npush_valid = pe_enable && !stall\n  && !soft_reset && cu_busy"]

            FIFO_PUSH --> ARM_READ["ARM APB reads:\nresult[0] = CGRA_RESULT_ROW0  (APB 0x58)\nresult[1] = CGRA_RESULT_ROW1  (APB 0x5C)\nresult[2] = CGRA_RESULT_ROW2  (APB 0x60)\nresult[3] = CGRA_RESULT_ROW3  (APB 0x64)\n\n(guard: if g*4+k >= n_outputs, result[k]=0)"]
        end

        ARM_READ --> STORE_OUT["Store fc1_out[g*4+0..3]\n= result[0..3]"]
    end

    STORE_OUT --> NEXT_G["g++"]
    NEXT_G --> GROUP_CHECK

    FC1_DONE(["FC1 complete\nfc1_out[0..63] = raw dot-products\nfor all 64 neurons"])
```

---

## Flowchart 4: PE Array Internal State During MAC Loop

This zooms into what happens **inside the 4×4 array** at the circuit level during a single pass.

```mermaid
flowchart LR
    subgraph TILE["Tile Memory (4 banks, all identical)"]
        TM["bank0..3[tile_base_offset*16 + pc]\n= x[pass*16 + pc]\nBRAM: 1 cycle read latency\nAddress uses next_context_pc\n(prefetch for correct alignment)"]
    end

    subgraph ROW0["Row 0 (neuron g*4+0)"]
        subgraph PE0["PE[0] — col=0 MAC unit"]
            D0["Stage-1 decode\nop=MAC\noperand0=data_in_w=x[k]\noperand1=SPM[k]=W[n0][k]"]
            M0["Stage-2 multiply\nmult=x[k]×W[n0][k]\n(DSP48, 64-bit)"]
            A0["Stage-3 accumulate\nacc+=mult\nRF[0]=mac_result_sat\nroute=0: no east\nalu_result stays local"]
        end
        D0-->M0-->A0

        subgraph PE1["PE[1] — col=1 relay"]
            P1["PASS0(SRC_W,East)\nforwards PE[0].alu_result_r\n(only active during readout run\nnot during MAC loop)"]
        end

        subgraph PE2["PE[2] — col=2 relay"]
            P2["PASS0(SRC_W,East)\nforwards PE[1].alu_result_r"]
        end

        subgraph PE3["PE[3] — col=3 relay"]
            P3["PASS0(SRC_W,East)\nforwards PE[2].alu_result_r\n→ edge_out_e[0]\n→ RESULT_ROW0"]
        end
    end

    subgraph ROW1["Row 1 (neuron g*4+1) — identical structure"]
        PE4["PE[4] MAC\nW[n1][k]"] --> PE5["PE[5] relay"] --> PE6["PE[6] relay"] --> PE7["PE[7] → RESULT_ROW1"]
    end

    subgraph ROW2["Row 2 (neuron g*4+2)"]
        PE8["PE[8] MAC\nW[n2][k]"] --> PE9["PE[9] relay"] --> PE10["PE[10] relay"] --> PE11["PE[11] → RESULT_ROW2"]
    end

    subgraph ROW3["Row 3 (neuron g*4+3)"]
        PE12["PE[12] MAC\nW[n3][k]"] --> PE13["PE[13] relay"] --> PE14["PE[14] relay"] --> PE15["PE[15] → RESULT_ROW3"]
    end

    TILE -->|"row_data[0]\n= x[pass*16+pc]"| D0
    TILE -->|"row_data[1]"| PE4
    TILE -->|"row_data[2]"| PE8
    TILE -->|"row_data[3]"| PE12

    subgraph SPM_ROW["PE SPMs (per-PE weight storage)"]
        SPM0["PE[0].spm[0..399]\n= W[g*4+0][0..399]"]
        SPM4["PE[4].spm[0..399]\n= W[g*4+1][0..399]"]
        SPM8["PE[8].spm[0..399]\n= W[g*4+2][0..399]"]
        SPM12["PE[12].spm[0..399]\n= W[g*4+3][0..399]"]
    end

    SPM0 -->|"spm_addr=pass*16+pc\nW[n0][k]"| D0
    SPM4 --> PE4
    SPM8 --> PE8
    SPM12 --> PE12

    subgraph CU["Control Unit"]
        FSM["IDLE → RUN → FINISH\npc_counter: 0→1→...→15→0 (loop)\ntile_base_offset: inc on loop_wrap\nloop_count: 24→23→...→0"]
        LW["loop_wrap_o = pe_enable\n&& !stall\n&& pc==loop_end\n&& loop_count>0"]
        AD["array_done = loops_done\n&& pe_enable\n&& pc==cu_pc_end=15"]
    end

    subgraph RESULT_FIFO["Result FIFO (per inference, readout phase only)"]
        RF_PUSH["Push: edge_out_e[0..3]\nevery active CU cycle\nduring readout run\nonly (route=East active)"]
        RESULT_ROW["RESULT_ROW0 = fifo_head[0]\nRESULT_ROW1 = fifo_head[1]\nRESULT_ROW2 = fifo_head[2]\nRESULT_ROW3 = fifo_head[3]\n→ ARM reads after cu_wait()"]
    end

    PE3 -->|"edge_out_e[0]\n(readout phase only)"| RF_PUSH
    PE7 -->|"edge_out_e[1]"| RF_PUSH
    PE11 -->|"edge_out_e[2]"| RF_PUSH
    PE15 -->|"edge_out_e[3]"| RF_PUSH
    RF_PUSH --> RESULT_ROW
```

---

## Flowchart 5: Complete Inference End-to-End (FC1 + FC2 + ARM Post)

```mermaid
flowchart TD
    START(["ARM: receive fc_input\n400 INT32 activations at\n0x00220000\n(from Conv/Pool CGRA or ARM stages)"])

    START --> FC1_PRELOAD["FC1 Activation Preload\ncgra_dma(0x00220000, TILE_BCAST, 1600)\n~8 μs  (400 AXI reads + 1600 tile writes)"]

    FC1_PRELOAD --> FC1_GROUPS

    subgraph FC1_LOOP["FC1: 16 Groups × 5 Steps each"]
        FC1_GROUPS["g = 0"]
        FC1_GROUPS --> FC1_GQ{{"g < 16?"}}

        FC1_GQ -->|"Yes"| FC1_SPM["Step 1: SPM load\n4 SG-DMA descs\n4 × 1600B = 6400B\n~8 μs"]
        FC1_SPM --> FC1_CLR["Step 2: ACC_CLR mini-run\n1 SG-DMA + 3-cycle CU run\n~1 μs"]
        FC1_CLR --> FC1_MAC_RST["Step 3: MAC restore\n1 SG-DMA\n<1 μs"]
        FC1_MAC_RST --> FC1_MAC["Step 4: MAC loop\n25 passes × 16 cycles = 400 MAC cycles\n@ 50 MHz = 8 μs  (excl. DMA overhead)"]
        FC1_MAC --> FC1_RDO["Step 5: Readout\n1 SG-DMA + 16-cycle CU run\n~1 μs"]
        FC1_RDO --> FC1_READ["ARM reads RESULT_ROW0..3\nfc1_out[g*4..g*4+3]"]
        FC1_READ --> FC1_NEXT["g++"]
        FC1_NEXT --> FC1_GQ

        FC1_GQ -->|"No, g=16"| FC1_DONE
    end

    FC1_DONE["FC1 done\nfc1_out[0..63] = raw INT32 dot-products\n~320 μs total"]

    FC1_DONE --> ARM_BIAS1

    subgraph ARM_POST1["ARM Post-Processing FC1"]
        ARM_BIAS1["Add bias[0..63] (INT32)\nfc1_out[n] += bias1[n]"]
        ARM_BIAS1 --> ARM_RELU["ReLU: fc1_out[n] = max(0, fc1_out[n])"]
        ARM_RELU --> ARM_QUANT["Quantize INT32 → INT16 or INT32\nact64[n] = clip(fc1_out[n] >> shift)"]
    end

    ARM_QUANT --> FC2_PRELOAD

    subgraph FC2["FC2 (64→10), 3 Groups"]
        FC2_PRELOAD["FC2 Activation Preload\ncgra_dma(act64_ddr, TILE_BCAST, 256)\n~1 μs"]
        FC2_PRELOAD --> FC2_G["g = 0"]
        FC2_G --> FC2_GQ{{"g < 3?"}}

        FC2_GQ -->|"Yes"| FC2_SPM["Step 1: SPM load\n4 × 256B\n~1 μs"]
        FC2_SPM --> FC2_CLR["Step 2: ACC_CLR\n~0.5 μs"]
        FC2_CLR --> FC2_MAC_RST["Step 3: MAC restore\n<0.5 μs"]
        FC2_MAC_RST --> FC2_MAC["Step 4: MAC loop\nLOOP_COUNT=3\n4 passes × 16 = 64 cycles\n~1.3 μs"]
        FC2_MAC --> FC2_RDO["Step 5: Readout ~0.5 μs"]
        FC2_RDO --> FC2_READ["ARM reads RESULT_ROW0..3\nfc2_out[g*4..g*4+3]\n(guard: last group: only 2 valid)"]
        FC2_READ --> FC2_NEXT["g++"]
        FC2_NEXT --> FC2_GQ

        FC2_GQ -->|"No, g=3"| FC2_DONE
    end

    FC2_DONE["FC2 done\nfc2_out[0..9] = raw INT32 logits\n~10 μs total"]

    FC2_DONE --> ARM_BIAS2

    subgraph ARM_POST2["ARM Post-Processing FC2"]
        ARM_BIAS2["Add bias2[0..9]"]
        ARM_BIAS2 --> ARGMAX["argmax(fc2_out[0..9])\n→ idx of maximum value"]
    end

    ARGMAX --> RESULT(["Predicted digit: 0-9\nCGRA total: ~330 μs\nARM baseline: ~1.26 ms\nSpeedup: 3.81×"])
```

---

## Timing Summary

```
Boot-time (once):
  Build chains + init_chain + mac_restore_chain: ~50 μs

Per-inference:
  FC1 tile preload (400 words broadcast):         ~8 μs
  FC1 group loop × 16:
    SPM load (4×1600B SG-DMA):   ~8 μs × 16 = 128 μs
    ACC_CLR + restore:            ~2 μs × 16 =  32 μs
    MAC loop (400 cycles):        ~8 μs × 16 = 128 μs
    Readout:                      ~1 μs × 16 =  16 μs
    ─────────────────────────────────────────────────
    FC1 subtotal:                               ~312 μs

  ARM bias+ReLU+quant FC1:                        ~5 μs

  FC2 tile preload (64 words):                    ~1 μs
  FC2 group loop × 3:                            ~10 μs

  ARM bias+argmax FC2:                            ~1 μs
  ─────────────────────────────────────────────────────
  Total CGRA path:                              ~329 μs
  ARM-only baseline:                           ~1.26 ms
  Silicon-validated speedup:                      3.81×
```

---

*All timing figures from silicon measurements on Haoyue board (XC7Z020, 50 MHz CGRA, 666 MHz ARM). Source: `bench_cgra.c` Cat 14, `demo_mnist_per_stage.c`.*
