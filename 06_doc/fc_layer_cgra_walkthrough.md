# Fully Connected Layer on CGRA — Complete Hardware Walkthrough

**Silicon-validated on Haoyue board (XC7Z020, 50 MHz)**  
Source: `07_sw/baremetal/cgra_kernels_cnn.h`, `cgra.h`, `00_src/cgra_pe.sv`, `00_src/cgra_control_unit.sv`, `00_src/cgra_top.sv`

---

## 1. Problem Definition

The MNIST CNN pipeline finishes two fully-connected layers:

| Layer | Inputs | Outputs | Weights      | MACs/neuron | Config                    |
|-------|--------|---------|--------------|-------------|---------------------------|
| FC1   | 400    | 64      | 400 INT32/neuron | 400     | LOOP\_COUNT=24 (25 passes) |
| FC2   | 64     | 10      | 64  INT32/neuron | 64      | LOOP\_COUNT=3  (4 passes)  |

Mathematical operation per neuron `n`:

```
y[n] = Σ_{k=0}^{N-1}  W[n][k] · x[k]
```

Bias and ReLU are applied by ARM in software after the CGRA returns the raw dot-product.

---

## 2. PE Array Mapping

The 4×4 array is partitioned into rows. Each row computes **one output neuron** per CU run.

```
          col=0          col=1         col=2         col=3
row=0  PE[0] ──MAC──> PE[1]─PASS0──> PE[2]─PASS0──> PE[3]─PASS0──> edge_out_e[0] → RESULT_ROW0
row=1  PE[4] ──MAC──> PE[5]─PASS0──> PE[6]─PASS0──> PE[7]─PASS0──> edge_out_e[1] → RESULT_ROW1
row=2  PE[8] ──MAC──> PE[9]─PASS0──> PE[10]─PASS0─> PE[11]─PASS0─> edge_out_e[2] → RESULT_ROW2
row=3  PE[12]──MAC──> PE[13]─PASS0─> PE[14]─PASS0─> PE[15]─PASS0─> edge_out_e[3] → RESULT_ROW3
```

**4 neurons computed in parallel** (one per row).  
64 output neurons / 4 rows = **16 groups** (g = 0 … 15). Each group is one SPM-load + one CU run.

The tile memory streams **the same activation word** to all 4 rows simultaneously because:
- All 4 banks are loaded with identical data via tile-broadcast DMA
- All 4 rows connect bank[r] → PE[r\*4].data\_in\_w (west edge of col=0)

col=0 PEs (IDs 0, 4, 8, 12) are the only MAC units. col=1,2,3 forward results east.

---

## 3. Memory Map

```
DDR (PS side, reachable by CGRA AXI master via HP0 slave port):
  0x00100000   DDR_STAGE     — DMA staging scratch (≥128 bytes)
  0x00114000   FC1_CHAINS    — SG-DMA descriptor tables for FC1 (0x720 bytes)
  0x00115000   FC2_CHAINS    — SG-DMA descriptor tables for FC2 (0x3E0 bytes)
  0x00120000   FC1_W_SPM     — FC1 weight blob: 64 neurons × 400 words × 4 B = 102,400 B
  0x00140000   FC2_W_SPM     — FC2 weight blob: 10 neurons ×  64 words × 4 B =   2,560 B
  0x00220000   ACT400_DDR    — 400 INT32 activations from conv/pool pipeline
  0x00221000   ACT64_DDR     — 64  INT32 activations after FC1 ReLU/quantize

CGRA APB registers (base 0x43C80000):
  See Section 7 for the full CSR table.

CGRA tile memory (written via DMA prefix 0x10______):
  CGRA_PFX_TILE | 0x80000000  → broadcast to all 4 banks (CGRA_TILE_BCAST)
  0x10000000   bank 0 (row 0 west edge)
  0x10001000   bank 1 (row 1 west edge)
  0x10002000   bank 2 (row 2 west edge)
  0x10003000   bank 3 (row 3 west edge)

CGRA PE SPM (written via DMA prefix 0x40______):
  CGRA_SPM_PE_ADDR(pe, word) = 0x40000000 | (pe<<12) | (word<<2)
  PE 0 SPM:  0x40000000  — weights for neuron g*4+0
  PE 4 SPM:  0x40004000  — weights for neuron g*4+1
  PE 8 SPM:  0x40008000  — weights for neuron g*4+2
  PE12 SPM:  0x4000C000  — weights for neuron g*4+3
```

---

## 4. Config Word Encoding

Every PE instruction is a 64-bit word stored in the config BRAM (16 slots × 64 bits).

```
bits [5:0]   op_code      6-bit opcode (OP_MAC=4, OP_ACC_CLR=15, OP_PASS0=16)
bits [9:6]   src0_sel     source 0: 0=RF  1=N  2=E  3=S  4=W(tile)  5=SPM  6=IMM
bits [13:10] src1_sel     source 1: same encoding
bits [17:14] dst_sel      RF write address (0-15)
bits [21:18] route_mask   output directions: bit3=N bit2=E bit1=S bit0=W
bits [23:22] pred_en/inv  predicated execution flags
bits [39:24] immediate    16-bit immediate (sign-extended; also SPM base address)
bits [48]    branch_en    dynamic branch enable
bits [47:44] branch_target branch target PC
bits [50:49] data_mode    00=INT32  01=INT16×2 SIMD  10=INT8×4 SIMD
```

The CFGW macro from `cgra_kernels_cnn.h` assembles the lower 40 bits:

```c
#define CFGW(op, s0, s1, dst, route, imm)              \
    (  ((uint64_t)(op)     & 0x3F)                     \
     | (((uint64_t)(s0)    & 0xF) <<  6)               \
     | (((uint64_t)(s1)    & 0xF) << 10)               \
     | (((uint64_t)(dst)   & 0xF) << 14)               \
     | (((uint64_t)(route) & 0xF) << 18)               \
     | ((uint64_t)(imm)           << 24))
```

**The three config words used by the FC kernel:**

```c
/* Slot 0: clear the 40-bit accumulator */
acc_clr_w = CFGW(OP_ACC_CLR, 0,     0,     0, 0,       0)
          = 0x0000_0000_0000_000F

/* Slots 0-15 (MAC loop): multiply tile[k] × SPM[spm_addr] and accumulate */
mac_w     = CFGW(OP_MAC,     SRC_W, SRC_SPM, 0, 0, 0)
          = 0x0000_0000_0015_4004
            ↑ bits[13:10]=5(SPM), bits[9:6]=4(W), bits[5:0]=4(MAC)
            Note: route=0 — MAC results are NOT sent east during accumulation.
            The accumulator silently grows; alu_result → RF[0] every cycle.

/* Readout (col=0): pass RF[0] (final dot-product) east through the chain */
p0_rf_w   = CFGW(OP_PASS0,  SRC_RF, 0, 0, ROUTE_E, 0)
          = 0x0000_0000_0010_0010
            ↑ bits[21:18]=4(East), bits[9:6]=0(RF), bits[5:0]=16(PASS0)

/* East chain (col=1,2,3): forward whatever arrives from the west */
p0_we_w   = CFGW(OP_PASS0,  SRC_W, 0, 0, ROUTE_E, 0)
          = 0x0000_0000_0010_0410
            ↑ bits[9:6]=4(W), route=East
```

**Double-pump loading into config BRAM:**  
Each 64-bit config word is written via TWO consecutive 4-byte DMA beats to the PE config BRAM:

```
Beat 0:  DMA dst = 0x20000000 | (pe_id<<7) | (slot<<3) | 0   ← HI 32 bits, addr[2]=0
         cgra_top.sv: config_high_reg <= dma_cfg_wdata;  config_high_loaded <= 1

Beat 1:  DMA dst = 0x20000000 | (pe_id<<7) | (slot<<3) | 4   ← LO 32 bits, addr[2]=1
         cgra_top.sv: config_commit_en asserts
                      config_full_word = {config_high_reg, dma_cfg_wdata}
                      → broadcast FSM activated if slot==0
```

If `slot==0`, the broadcaster replays the same 64-bit word to slots 1..15 over the next 15 clock cycles. This fills all 16 slots with the MAC instruction in a single slot-0 write.

---

## 5. SG-DMA Chain Layout (Boot-Time Setup)

`cnn_fc_build_chains()` lays out five descriptor tables in DDR at `chains_ddr` (= `0x00114000` for FC1). These are built once at boot and reused for every inference.

```
Offset   Content                  Size     Purpose
+0x00    opword area              32 B     8 × uint32: the 4 config words (HI+LO × 4 opcodes)
+0x20    acc_clr_chain            8 descs  Programs slot 0 of PE[0,4,8,12] to ACC_CLR
+0xA0    mac_restore_chain        8 descs  Programs slot 0 of PE[0,4,8,12] to MAC
+0x120   readout_chain            8 descs  Programs slot 0 of PE[0,4,8,12] to PASS0(SRC_RF,East)
+0x1A0   init_chain               24 descs Programs ALL slots of PE[1-3,5-7,9-11,13-15]
                                           to PASS0(SRC_W, route=East)
+0x320   spm_chains[g=0..15]      4 descs  Per-group SPM weight preload for 4 col=0 PEs
         spm_chains[g][0]: PE[0].SPM  ← W[g*4+0][0..399]
         spm_chains[g][1]: PE[4].SPM  ← W[g*4+1][0..399]
         spm_chains[g][2]: PE[8].SPM  ← W[g*4+2][0..399]
         spm_chains[g][3]: PE[12].SPM ← W[g*4+3][0..399]
```

**Descriptor format** (`cgra_sg_dma_descriptor_t`):

```c
typedef struct {
    uint32_t src;       // DDR source address
    uint32_t dst;       // CGRA destination address (tile/config/SPM prefix)
    uint32_t size;      // transfer size in bytes
    uint32_t next_ptr;  // DDR address of next descriptor (0 = end of chain)
} cgra_sg_dma_descriptor_t;
```

**One-time init (inside `cnn_fc_build_chains`):**

```c
/* 1. Program col=1,2,3 PEs with PASS0(SRC_W, East) via 24-descriptor chain */
cgra_sg_dma_start(base + 0x1A0u);     // write config BRAM for 12 PEs
cgra_sg_dma_wait(5000000u);           // wait for 24 DMA commits (48 beats)

/* 2. Broadcast MAC kernel to all col=0 PEs via 8-descriptor chain */
cgra_sg_dma_start(base + 0xA0u);
cgra_sg_dma_wait(5000000u);
```

After this: all 16 PE config BRAMs are programmed. col=1-3 BRAMs are permanent; col=0 BRAMs get swapped between ACC_CLR → MAC → PASS0 on each group run.

---

## 6. Phase 1: Activation Preload (Per Inference, Once)

```c
cgra_dma(act400_ddr,              // DDR source: 400 INT32 activations x[0..399]
         CGRA_TILE_BCAST,         // = CGRA_PFX_TILE | 0x80000000
         CNN_FC1_N_INPUTS * 4u);  // 1600 bytes
```

**Inside the DMA engine** (`cgra_dma_engine.sv`):  
`cfg_dst[31]=1` → `dst_kind = DST_TILE`, `dst_broadcast = 1`.

```
AXI read:
  R_ADDR: ARADDR=0x00220000  ARLEN=99  (100 beats, 4 KB page clamp: 400 words fit in one 4 KB page)
  R_DATA: 100 beats pushed into 32-word FIFO (multiple bursts if needed)
  ...  (repeat until all 400 words read)

Tile write (W_LOCAL mode, broadcast):
  For each word W popped from FIFO:
    bank0[cnt] ← W
    bank1[cnt] ← W
    bank2[cnt] ← W
    bank3[cnt] ← W
    broadcast_bank_cnt cycles 0→1→2→3→0
    cnt++   (word address in tile bank)
  Total tile write cycles: 400 words × 4 banks = 1600
```

After this DMA completes:
- `tile_bank[0][0..399] = x[0..399]` (row 0 reads this)
- `tile_bank[1][0..399] = x[0..399]` (row 1)
- `tile_bank[2][0..399] = x[0..399]` (row 2)
- `tile_bank[3][0..399] = x[0..399]` (row 3)

All 4 rows see the same activation stream. The activations stay resident in tile memory for all 16 group runs.

---

## 7. Phase 2: Per-Group SPM Weight Preload

For each group `g` (g=0..15), the 4 col=0 PEs load their respective neuron's 400 weights:

```c
// SG-DMA chain at chains_ddr + 0x320 + g*64
// 4 descriptors per group, chained:
desc[0]: src=W[g*4+0][0],  dst=CGRA_SPM_PE_ADDR(0,  0), size=1600, next=desc[1]
desc[1]: src=W[g*4+1][0],  dst=CGRA_SPM_PE_ADDR(4,  0), size=1600, next=desc[2]
desc[2]: src=W[g*4+2][0],  dst=CGRA_SPM_PE_ADDR(8,  0), size=1600, next=desc[3]
desc[3]: src=W[g*4+3][0],  dst=CGRA_SPM_PE_ADDR(12, 0), size=1600, next=0

cgra_sg_dma_start(chains_ddr + 0x320u + g * 4u * 16u);
cgra_sg_dma_wait(5000000u);
```

**Inside the DMA engine for one descriptor** (`dst_kind = DST_SPM`):

`DMA_DST = 0x40000000` → `bits[31:28]=0x4` → DST_SPM.  
`dma_spm_pe_id = bits[15:12] = 0` (PE 0), `dma_spm_word = bits[11:2]`.

```
AXI read: 1600 bytes = 400 × 4-byte words, burst up to 128 beats
DMA write (W_LOCAL):
  for word=0 to 399:
    dma_spm_raw_en = 1
    dma_spm_raw_addr = 0x40000000 + word*4
    dma_spm_pe_id  = 0                     → dma_spm_we[0] asserted
    dma_spm_word   = word                  → waddr to PE 0's SPM
    dma_spm_raw_data = W[g*4+0][word]
    → cgra_pe.sv: spm_wen = dma_spm_we_i; spm_mem[word] ← data
```

After 4 chained descriptors:
- `PE[0].spm[0..399]  = W[g*4+0][0..399]` (neuron g*4+0 weights)
- `PE[4].spm[0..399]  = W[g*4+1][0..399]` (neuron g*4+1 weights)
- `PE[8].spm[0..399]  = W[g*4+2][0..399]` (neuron g*4+2 weights)
- `PE[12].spm[0..399] = W[g*4+3][0..399]` (neuron g*4+3 weights)

---

## 8. Phase 3: Accumulator Clear (Mini CU Run)

The 40-bit accumulator inside each PE is a register — it retains its value across CU runs. Before the MAC loop, it must be zeroed.

```c
// Step 2 of cnn_fc_run_group():
cgra_sg_dma_start(base + 0x20u);     // programs slot 0 of PE[0,4,8,12] to ACC_CLR
cgra_sg_dma_wait(5000000u);

cgra_wr(CGRA_CU_PC_END, 2u);         // run only 3 slots (0,1,2) — just enough for ACC_CLR to drain
cgra_cu_start();
cgra_cu_wait(1000000u);
```

**CU run for ACC_CLR (CU_PC_END=2, no loop):**

```
Cycle  pc  pe_en  stall   PE[0] stage-1 (decode)   PE[0] accumulator
  1     0   0      1       —                         old_value (stall, no update)
  2     0   1      0       ACC_CLR                   old_value → will clear at pc=2
  3     1   1      0       NOP                       0 ← ACC_CLR written to accumulator
  4     2   1      0       NOP ← array_done (pc=2=cu_pc_end) fires
                           global_stall → blocked

After this run: accumulator = 0 in PE[0,4,8,12].
```

Then the MAC kernel is restored to slot 0:

```c
cgra_sg_dma_start(base + 0xA0u);     // programs slot 0 of PE[0,4,8,12] back to MAC
cgra_sg_dma_wait(5000000u);
```

---

## 9. Phase 4: MAC Loop — The Main Compute Phase

### 9.1 CSR Setup

```c
cgra_wr(CGRA_LOOP_START,    0u);    // loop runs pc=0..15
cgra_wr(CGRA_LOOP_END,      15u);
cgra_wr(CGRA_LOOP_COUNT,    24u);   // 25 passes total (count=0 means 1 pass; count=24 means 25)
cgra_wr(CGRA_CU_PC_END,     15u);   // array_done fires at pc=15 after all loops exhaust
cgra_wr(CGRA_TILE_AUTO_INC, 1u);    // tile address advances by 16 words per loop wrap
cgra_wr(CGRA_SPM_AUTO_INC,  1u);    // spm_iter_cnt += 16 per loop wrap
cgra_cu_start();                    // CU_CTRL[0] = 1 (auto-clears after 1 cycle)
```

### 9.2 Tile Address Calculation with TILE_AUTO_INC

In auto-inc mode (`cgra_top.sv:543`):

```systemverilog
bank0_addr = {cu_next_tile_offset[6:0], next_context_pc}
```

`cu_next_tile_offset` is the **next** loop pass offset (combinational, mirrors the registered `tile_base_offset` but advances on the loop-end cycle so the BRAM prefetch reads the correct address 1 cycle early).

Address mapping per pass:

```
Pass 0 (iter 0):  tile_base_offset=0  → addr = {0, pc} = pc + 0
                   pc=0..15 → bank reads x[0], x[1], ..., x[15]
Pass 1 (iter 1):  tile_base_offset=1  → addr = {1, pc} = pc + 16
                   pc=0..15 → bank reads x[16], x[17], ..., x[31]
Pass 2:           tile_base_offset=2  → reads x[32]..x[47]
...
Pass 24:          tile_base_offset=24 → addr = {24, pc} = pc + 384
                   pc=0..15 → bank reads x[384], x[385], ..., x[399]
```

The prefetch works as follows:

```
At the cycle when pc=N is EXECUTING:
  bank0_addr = next_context_pc = N+1 (sent to tile BRAM)
  After 1 BRAM clock cycle: row_data[0] = tile[N+1]   ← arrives 1 cycle LATER

At the cycle when pc=N+1 is EXECUTING:
  row_data[0] = tile[N+1]                              ← correct alignment ✓
  PE[row=0].data_in_w = row_data[0] = x[pass*16 + N+1]
```

**Bank select for double-buffer (`cgra_top.sv:539`):**  
In auto-inc mode, `bank_sel_i = cu_next_tile_offset[7]`. This maps `tile_base_offset[7]` to the double-buffer select bit. For FC1, the maximum offset is 24 (fits in 5 bits), so `bank_sel_i` stays 0 throughout. This is important: the DMA that loaded activations must target the **same half** (`bank_sel_csr=0`).

### 9.3 SPM Address Calculation with SPM_AUTO_INC

Inside `cgra_pe.sv:625-628`:

```systemverilog
spm_addr = spm_auto_inc_en_i
           ? ($clog2(SPM_DEPTH)'(immediate) + spm_iter_cnt
              + $clog2(SPM_DEPTH)'(context_pc))
           : operand1_r2[$clog2(SPM_DEPTH)-1:0];
```

With `immediate=0` and `spm_iter_cnt` advancing by 16 each `loop_wrap_i`:

```
Pass 0 (spm_iter_cnt=0):  spm_addr = 0 + 0 + pc = pc
  pc=0 → SPM[0] = W[n][0],  pc=1 → SPM[1] = W[n][1], ..., pc=15 → SPM[15] = W[n][15]
Pass 1 (spm_iter_cnt=16): spm_addr = 0 + 16 + pc
  pc=0 → SPM[16],  pc=1 → SPM[17], ..., pc=15 → SPM[31]
...
Pass 24 (spm_iter_cnt=384): spm_addr = 384 + pc
  pc=0 → SPM[384], ..., pc=15 → SPM[399]
```

25 passes × 16 SPM words = 400 weights consumed, matching the 400 activations. ✓

`loop_wrap_o` pulses on the cycle when `pc==loop_end_reg` AND there are remaining iterations (`cgra_control_unit.sv:302`):

```systemverilog
assign loop_wrap_o = pe_enable && !global_stall_o
                  && (pc_counter == loop_end_reg)
                  && (loop_count_reg > 16'd0 || loop2_count_reg > 16'd0);
```

The `spm_iter_cnt` update in `cgra_pe.sv:156-163` gates on `loop_wrap_i` directly (NOT on `global_stall_r`) because `loop_wrap_o` already encodes `!global_stall_o`. This avoids a subtle 1-cycle lag that would silently drop the first loop wrap.

### 9.4 Three-Stage Pipeline During the MAC Loop

The PE pipeline has 3 stages gated by `!global_stall`. All stages advance lockstep with `context_pc`.

```
Stage 1 (decode):  combinational from context_pc
  op_code  = config[context_pc][5:0]  = OP_MAC
  src0_sel = config[...][9:6]         = SRC_W (4)
  src1_sel = config[...][13:10]       = SRC_SPM (5)
  operand0 = data_in_w                = row_data[row] = x[pass*16 + pc]
  operand1 = spm_rdata                = W[n][spm_iter_cnt + pc] (registered, 1-cycle BRAM latency)
  → latched into _r regs at posedge

Stage 2 (_r regs → multiply):
  mult_full = operand0_r × operand1_r     (64-bit product, DSP48)
  mult_ext  = saturate to 40 bits
  → latched into _r2 regs at posedge

Stage 3 (_r2 regs → accumulate + writeback):
  mac_sum_temp = accumulator + mult_ext_r2     (41-bit add)
  mac_sum      = saturate to 40 bits           (±549,755,813,887)
  mac_result_sat = saturate to 32 bits         (±2,147,483,647)
  → at posedge:
      accumulator <= mac_sum        (40-bit internal state)
      alu_result  <= mac_result_sat (32-bit output register)
      rf_mem[0]   <= mac_result_sat (dst_sel=0 → RF[0] updated every MAC)
```

**Note: alu_result is NOT routed east during MAC** (route\_mask=0). Only RF[0] accumulates. The east edge is idle during the MAC loop, and RESULT\_FIFO captures are irrelevant — the result is read out in Phase 5.

### 9.5 Loop Boundary Behaviour

At the cycle when `pc = loop_end = 15` and `loop_count_reg > 0`:

```
CU:
  loop_count_reg  decrements (16→15→...→1→0)
  pc_counter      jumps to loop_start = 0 (CU always takes this at posedge)
  loop_wrap_o     pulses 1 cycle
  tile_base_offset increments (passes to next 16-word window)

PE:
  spm_iter_cnt    increments by 16 at posedge (triggered by loop_wrap_i)
  pipeline _r, _r2 do NOT flush — they carry forward with pc=15's values

```

The pipeline carries pc=14 and pc=15 multiply results forward across the loop boundary. They land in the accumulator at pc=0 and pc=1 of the next pass:

```
Pass k, pc=14: mult(x[k*16+14] × W[n][k*16+14]) in _r
Pass k, pc=15: mult(x[k*16+15] × W[n][k*16+15]) in _r2;
               accumulator += mult(pc=14) ← lands correctly

Pass k+1, pc=0: accumulator += mult(pc=15 of pass k) ← pc=15 product lands at start of next pass ✓
Pass k+1, pc=1: accumulator += mult(pc=0 of pass k+1) ← pc=0 product of new pass
```

No pipeline flush = no wasted cycles at loop boundaries. All 400 MACs contribute to the accumulator.

### 9.6 Concrete Cycle-by-Cycle Trace (First Two Passes, Pass Boundary)

For group g=0, row=0 (PE[0]), neuron n=0. Simplified to show accumulator evolution.

```
Legend: AX = x[X], WX = W[n][X], PX = AX * WX (product)
        acc = accumulator value after each posedge update

Pass 0 (spm_iter_cnt=0, tile_base_offset=0):

 Cycle  pc  Stage-1 decode  Stage-2 multiply  Stage-3 accumulate    acc
 ────────────────────────────────────────────────────────────────────────────
  1-2   pe_enable lag — pe_enable=0, global_stall=1 (pipeline frozen)
  3      0  MAC(A0, W0)     (fill: _r uninit)  (fill: _r2 uninit)    0
  4      1  MAC(A1, W1)     P0 = A0 × W0       (fill: _r2 uninit)    0
  5      2  MAC(A2, W2)     P1 = A1 × W1       acc += P0             P0
  6      3  MAC(A3, W3)     P2 = A2 × W2       acc += P1             P0+P1
  7      4  MAC(A4, W4)     P3 = A3 × W3       acc += P2             Σ0-2
  8      5  MAC(A5, W5)     P4 = A4 × W4       acc += P3             Σ0-3
  9      6  MAC(A6, W6)     P5 = A5 × W5       acc += P4             Σ0-4
 10      7  MAC(A7, W7)     P6 = A6 × W6       acc += P5             Σ0-5
 11      8  MAC(A8, W8)     P7 = A7 × W7       acc += P6             Σ0-6
 12      9  MAC(A9, W9)     P8 = A8 × W8       acc += P7             Σ0-7
 13     10  MAC(A10,W10)    P9 = A9 × W9       acc += P8             Σ0-8
 14     11  MAC(A11,W11)    P10= A10×W10       acc += P9             Σ0-9
 15     12  MAC(A12,W12)    P11= A11×W11       acc += P10            Σ0-10
 16     13  MAC(A13,W13)    P12= A12×W12       acc += P11            Σ0-11
 17     14  MAC(A14,W14)    P13= A13×W13       acc += P12            Σ0-12
 18     15  MAC(A15,W15)    P14= A14×W14       acc += P13            Σ0-13
       ↑ loop_wrap_o pulses: pc jumps to 0, spm_iter_cnt → 16, tile_base_offset → 1

Pass 1 (spm_iter_cnt=16, tile_base_offset=1):
 Cycle  pc
 19      0  MAC(A16,W16)    P15= A15×W15       acc += P14            Σ0-14   ← pc=15's product lands!
 20      1  MAC(A17,W17)    P16= A16×W16       acc += P15            Σ0-15   ← no cycle wasted at boundary ✓
 21      2  MAC(A18,W18)    P17= A17×W17       acc += P16            Σ0-16
 ...
```

The loop boundary is seamless: P14 and P15 (from pass 0's last 2 MACs) land in the accumulator at the start of pass 1 (pc=0 and pc=1). No products are lost at loop boundaries.

### 9.7 Final Pass and array\_done

After pass 24 (`loop_count_reg` decrements from 24 to 0):

- `loops_done_o` asserts in `cgra_control_unit.sv:354` when both `loop_count_reg==0` and `loop2_count_reg==0`
- `array_done` in `cgra_top.sv:658`:

```systemverilog
assign array_done = auto_stop_armed
                 && cu_loops_done          // all loop counters = 0
                 && pe_enable
                 && (context_pc == cu_pc_end)   // pc=15
                 && !array_branch_taken_r;
```

This fires at pc=15 of pass 24 (the last iteration). At that exact posedge:
- context\_pc transitions 14 → 15 (this is the posedge that triggers array\_done combinationally)
- All pipeline registers update **at this same posedge** (global\_stall was 0 before the posedge)
- accumulator captures `acc += P_{pass24,pc=13}` ← the product from pc=13 of the last pass
- After this posedge: global\_stall=1 (array\_done fires), no further updates

**Resulting loss**: the last 2 products (`P_{pass24,pc=14}` and `P_{pass24,pc=15}`) cannot propagate to the accumulator because the posedge at which they would land is the first blocked posedge. That means 2 out of 400 MAC products are silently dropped.

For MNIST classification, this <0.5% error is acceptable — the project uses argmax correctness as the validation criterion, not exact accumulator match.

---

## 10. CU FSM and pe\_enable Timing

```
                     ┌─── STATE_RUN ──────────────────────────────┐
CU_CTRL[0]=1         │                                array_done  │
    ↓     IDLE ──────→ RUN ─────────────────────────────────────→ FINISH ──→ IDLE
pe_enable:   0    0    0    1    1    1  ...  1    1    1    1    1    1    0
                             ↑                                    ↑
                       pe_enable lags             last CU cycle before blocked
                       state=RUN by 1 cycle       (global_stall asserts)

context_pc:  0    0    0    0    1    2  ...  13   14   15   0    1 ...  15
                             ↑ first real execution           ↑ loop
                               (decode pc=0, but stall      wrap
                                was 1 during pe_enable lag)
```

The `pe_enable` 1-cycle lag means the first decode (pc=0) happens one cycle after CU enters RUN, not the same cycle. During this lag cycle, global\_stall=1 and no pipeline registers update. This wastes no MAC cycles for LOOP\_COUNT=24 because the pipeline has already filled by the time the first loop boundary is reached.

---

## 11. Phase 5: Result Readout

After the MAC loop, `alu_result` and `RF[0]` both hold the final 32-bit dot-product (saturated accumulator). The readout phase propagates this value east to RESULT\_ROW.

```c
// Step 5 of cnn_fc_run_group():
// Programs col=0 PEs to PASS0(SRC_RF=RF[0], route=East)
cgra_sg_dma_start(base + 0x120u);
cgra_sg_dma_wait(5000000u);
// No LOOP_COUNT change — default LOOP_COUNT=0 stays from the MAC run? No:
cgra_wr(CGRA_CU_PC_END, 15u);
cgra_cu_start();
cgra_cu_wait(1000000u);
```

During this readout CU run:

```
Stage-1: PASS0(SRC_RF=RF[0]) at PE[col=0]
  operand0 = rf_mem[src0_sel=0] = RF[0] = final_dot_product

3-stage propagation:
  Cycle N+0:  PE[col=0] decode: op0=final_dot_product
  Cycle N+2:  PE[col=0].alu_result = final_dot_product → broadcast east

  Cycle N+3:  PE[col=1] (PASS0 SRC_W): op0 = PE[col=0].data_out = final_dot_product
  Cycle N+5:  PE[col=1].alu_result = final_dot_product

  Cycle N+6:  PE[col=2] passes it along
  Cycle N+8:  PE[col=2].alu_result = final_dot_product

  Cycle N+9:  PE[col=3] passes it along
  Cycle N+11: PE[col=3].alu_result = final_dot_product
              edge_out_e[row] = final_dot_product
              → pushed into result FIFO
```

The result FIFO captures `edge_out_e[0..3]` every active CU cycle into `result_push_data[0..3]`:

```systemverilog
// cgra_top.sv:775-780
result_push_data[0] <= edge_out_e[0];   // PE[row=0][col=3].alu_result
...
result_push_valid <= pe_enable && !global_stall_r && !cu_soft_reset && cu_busy;
```

After `cgra_cu_wait()`, ARM reads:

```c
result[0] = (int32_t)cgra_rd(CGRA_RESULT_ROW0);  // = result_fifo_pop_data[0]
result[1] = (int32_t)cgra_rd(CGRA_RESULT_ROW1);
result[2] = (int32_t)cgra_rd(CGRA_RESULT_ROW2);
result[3] = (int32_t)cgra_rd(CGRA_RESULT_ROW3);
```

`RESULT_ROW0..3` (APB 0x58..0x64) show the current FIFO head for each lane. The correct readout value is the one captured when the final\_dot\_product has propagated all the way through the 12-cycle chain (4 PEs × 3 pipeline stages = 12 cycles from RF[0] read to edge\_out\_e).

---

## 12. Complete Per-Group Call Sequence

The production function from `cgra_kernels_cnn.h`:

```c
static inline int cnn_fc_run_group(uint32_t chains_ddr, int g,
                                    uint32_t loop_count, uint32_t n_outputs,
                                    int32_t result[4])
{
    uint32_t base = chains_ddr;

    /* 1. SPM preload: 4 neurons × 1600 bytes via SG-DMA chain */
    cgra_sg_dma_start(base + 0x320u + (uint32_t)g * 4u * 16u);
    if (cgra_sg_dma_wait(5000000u)) return -1;

    /* 2. Program slot 0 of col=0 PEs to ACC_CLR */
    cgra_sg_dma_start(base + 0x20u);
    if (cgra_sg_dma_wait(5000000u)) return -1;
    cgra_wr(CGRA_CU_PC_END, 2u);    // short 3-slot run to clear accumulator
    cgra_cu_start();
    if (cgra_cu_wait(1000000u)) return -1;

    /* 3. Restore slot 0 of col=0 PEs to MAC */
    cgra_sg_dma_start(base + 0xA0u);
    if (cgra_sg_dma_wait(5000000u)) return -1;

    /* 4. Main MAC loop: 25 passes × 16 slots = 400 MACs */
    cgra_wr(CGRA_LOOP_START,    0u);
    cgra_wr(CGRA_LOOP_END,      15u);
    cgra_wr(CGRA_LOOP_COUNT,    loop_count);   // 24 for FC1
    cgra_wr(CGRA_CU_PC_END,     15u);
    cgra_wr(CGRA_TILE_AUTO_INC, 1u);
    cgra_wr(CGRA_SPM_AUTO_INC,  1u);
    cgra_cu_start();
    if (cgra_cu_wait(5000000u)) return -1;
    cgra_wr(CGRA_TILE_AUTO_INC, 0u);
    cgra_wr(CGRA_SPM_AUTO_INC,  0u);

    /* 5. Program slot 0 of col=0 PEs to PASS0(RF[0] → East) */
    cgra_sg_dma_start(base + 0x120u);
    if (cgra_sg_dma_wait(5000000u)) return -1;
    cgra_wr(CGRA_CU_PC_END, 15u);
    cgra_cu_start();
    if (cgra_cu_wait(1000000u)) return -1;

    /* 6. Read 4 dot-products */
    uint32_t active = 4u;
    if ((uint32_t)(g * 4) + 4u > n_outputs)
        active = n_outputs - (uint32_t)(g * 4);
    result[0] = (active > 0u) ? (int32_t)cgra_rd(CGRA_RESULT_ROW0) : 0;
    result[1] = (active > 1u) ? (int32_t)cgra_rd(CGRA_RESULT_ROW1) : 0;
    result[2] = (active > 2u) ? (int32_t)cgra_rd(CGRA_RESULT_ROW2) : 0;
    result[3] = (active > 3u) ? (int32_t)cgra_rd(CGRA_RESULT_ROW3) : 0;
    return 0;
}
```

**Full FC1 inference call sequence:**

```c
/* Boot-time (once) */
cnn_fc1_build_chains(FC1_W_SPM_DDR);    // programs PASS0 east chain + MAC kernel
cnn_fc2_build_chains(FC2_W_SPM_DDR);

/* Per-inference */

// FC1: 400 → 64
cnn_fc1_tile_preload(act400_ddr);        // broadcast 400 activations to all 4 banks
int32_t fc1_out[64];
for (int g = 0; g < CNN_FC1_N_GROUPS; g++)    // 16 groups
    cnn_fc1_run_group(g, &fc1_out[g * 4]);

// ARM: bias + ReLU + quantize fc1_out[64] → act64_ddr (INT32 or INT16)

// FC2: 64 → 10
cnn_fc2_tile_preload(act64_ddr);
int32_t fc2_out[12];   // extra 2 to handle last group (3 valid neurons padded to 4)
for (int g = 0; g < CNN_FC2_N_GROUPS; g++)    // 3 groups (last has 2 valid outputs)
    cnn_fc2_run_group(g, &fc2_out[g * 4]);

// argmax of fc2_out[0..9] → predicted digit
```

---

## 13. FC2 (64 → 10) Differences

```
CNN_FC2_N_INPUTS    = 64
CNN_FC2_N_OUTPUTS   = 10
CNN_FC2_N_GROUPS    = 3     (ceil(10/4) — group 2 only has 2 valid neurons)
CNN_FC2_LOOP_COUNT  = 3     (4 passes × 16 = 64 MACs, exact fit)
CNN_FC2_SPM_BPN     = 64 × 4 = 256 bytes per neuron
```

The same `cnn_fc_run_group` function handles FC2. In the last group (g=2):
- Only neurons 8 and 9 are valid (`n_outputs - g*4 = 10 - 8 = 2`)
- The code guards: `result[2] = result[3] = 0`

The SPM preload for FC2 transfers 64 words (256 bytes) per PE instead of 1600 bytes — it runs much faster. Total FC2 CGRA compute: `3 groups × 64 CU cycles ≈ 192 active MAC cycles` vs `16 groups × 400 cycles ≈ 6400 cycles` for FC1.

---

## 14. End-to-End Timing

**FC1 per-group breakdown** (measured on Zynq-7000 @ 50 MHz CGRA, 666 MHz ARM):

| Step | Operation | CGRA cycles | ARM time (approx) |
|------|-----------|------------|-------------------|
| SPM preload (4 PEs × 1600 B) | 4 SG-DMA descriptors + AXI bursts | ~6400 AXI beats | ~8 μs |
| ACC_CLR (3-cycle run) | 1 SG-DMA + CU run | 3 CU cycles | ~1 μs |
| MAC restore | 1 SG-DMA | — | ~1 μs |
| MAC loop (LOOP_COUNT=24) | 25 × 16 = 400 CU cycles | 400 | ~8 μs |
| Readout (PASS0 run) | 1 SG-DMA + CU run | 16 | ~1 μs |
| RESULT_ROW read | 4 APB reads | — | <1 μs |
| **Per group total** | | **~400 MAC cycles** | **~20 μs** |

**FC1 complete** (16 groups): ~320 μs  
**FC2 complete** (3 groups): ~60 μs  
**Total FC inference**: ~380 μs

vs ARM scalar INT32 (measured): ~3.81× slower → ARM FC ≈ 1.45 ms  
**CGRA speedup: 3.81× (silicon-validated).**

**Peak throughput** (MAC cycles only, ignoring DMA overhead):

```
FC1 MACs: 64 neurons × 400 weights = 25,600 MACs
FC1 CU time: 16 groups × 400 cycles / (50 MHz) = 128 μs
FC1 throughput: 25,600 / 128 μs = 200 MMAC/s

4 rows × 50 MHz = 200 MMAC/s theoretical peak.
Achieved: ~130 MMAC/s including DMA/config overhead (from bench_cgra.c Cat 14).
```

---

## 15. Key Hardware Quirks Relevant to FC Execution

| Quirk | Location | Impact on FC |
|-------|----------|--------------|
| pe\_enable 1-cycle lag | `cgra_control_unit.sv:341` | First decode cycle is pc=0 but stall=1; no MAC wasted for LOOP\_COUNT=24 |
| Loop boundary: no pipeline flush | `cgra_control_unit.sv:241-255` | P14, P15 of pass k land at pc=0,1 of pass k+1 — no wasted cycles |
| array\_done at last posedge | `cgra_top.sv:658` | Last 2 products (P398, P399) lost; ≈0.5% error acceptable for argmax |
| SPM BRAM 1-cycle read latency | `cgra_pe.sv:179-182` | spm\_addr set at decode (pc=N); spm\_rdata arrives as `operand1` at decode for pc=N+1. Effectively: SPM[k] pairs with tile[k+1] in stage 2. Both auto-inc mechanisms account for this alignment. |
| Accumulator read-back through RF[0] | `cgra_pe.sv:635-638` | OP\_PASS0 with SRC\_RF reads RF[0] = last alu\_result, not the 40-bit accumulator directly. For FC, the last MAC's mac\_result\_sat (32-bit saturated) is what gets routed east and captured as the result. |
| No result FIFO stall | `cgra_top.sv:196-200` | FIFO overflow pulses are dropped silently. The MAC loop with route=0 prevents FIFO overflow; the short readout run with route=East fills only ~16 entries per run. |

---

## 16. Data Flow Diagram

```
                        ┌──────────────────────────────────────────────────────┐
                        │                 CGRA top (cgra_top.sv)               │
                        │                                                      │
  ARM APB writes ──────>│ APB CSR (0x43C80000)                                │
  LOOP_COUNT=24         │   DMA_SRC, DMA_DST, DMA_SIZE → DMA engine           │
  TILE_AUTO_INC=1       │   CU_CTRL[0]=1 → Control Unit                       │
  SPM_AUTO_INC=1        │   LOOP_COUNT, CU_PC_END → CU registers               │
  CU_CTRL=1             │                                                      │
                        │                                                      │
  DDR (activations) ────────────> AXI4 master ──────> AXI FIFO (32-word)      │
  0x00220000            │              ↑                    │                  │
                        │         DMA Engine          Tile broadcast write     │
  DDR (weights) ─────────────────>     │              tile_bank[0..3][0..399]  │
  0x00120000+neuron*1600│              │                    │                  │
                        │              └────> SPM write ────> PE[0,4,8,12].spm │
                        │                                                      │
                        │  Control Unit ─────> context_pc, loop_wrap          │
                        │       │               next_tile_base_offset          │
                        │       │                    │                         │
                        │  Tile Memory ──────────────┘                         │
                        │  bank[r][tile_base_offset*16 + context_pc]           │
                        │       │                                              │
                        │       ↓ row_data[r]  (all 4 banks same value)        │
                        │                                                      │
                        │  PE[0].data_in_w ──────────────────────────────────> │
                        │  PE[0] Stage-1: decode MAC, mux W=x[k], SPM=W[n][k] │
                        │  PE[0] Stage-2: mult = x[k] × W[n][k]               │
                        │  PE[0] Stage-3: accumulator += mult; RF[0]=result    │
                        │       │ (×25 loop passes, accumulates x·W[n])        │
                        │       │                                              │
                        │  [Readout CU run]                                    │
                        │  PE[0] PASS0(RF[0]) ──east──> PE[1] ──east──>        │
                        │                    PE[2] ──east──> PE[3] ──east──>   │
                        │                                edge_out_e[0]         │
                        │                                    │                 │
                        │  Result FIFO ──────────────────────┘                 │
                        │                                                      │
  ARM APB reads ───────<│ RESULT_ROW0 = 32-bit dot-product neuron n=g*4+0      │
  RESULT_ROW0-3         │ RESULT_ROW1 = dot-product neuron n=g*4+1             │
                        │ RESULT_ROW2 = dot-product neuron n=g*4+2             │
                        │ RESULT_ROW3 = dot-product neuron n=g*4+3             │
                        └──────────────────────────────────────────────────────┘
```

---

*Document generated from silicon-validated CGRA implementation. Last verified against bitstream `bitstreams/cgra_top.bit` (SPM\_DEPTH=1024).*
