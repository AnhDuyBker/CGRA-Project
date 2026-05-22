# CGRA Fully-Connected Layer — Detailed Workflow

> **Scope.** This is the **current (v1) RTL behavior** of FC1 (400 → 64) on the
> 4×4 CGRA. v2 (all-16-PE) is a follow-up; this document is the baseline.
>
> All file:line references are anchored to the silicon-validated source.

---

## 1. Bird's-Eye Architecture

```
        ┌───────────────── DDR (PS, 1 GB) ────────────────┐
        │   activations  weights  SG-DMA descriptors      │
        └────────┬──────────────────────────────────────┬─┘
                 │  AXI4 master                         │
                 ▼                                      │
    ┌────────────────────────────────────────────────┐  │
    │              CGRA top (PL)                     │  │
    │  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │  │
    │  │  APB CSR │  │ Control  │  │  DMA Engine  │  │  │
    │  │  30 regs │  │   Unit   │  │ 32-word FIFO │  │  │
    │  └──────────┘  └────┬─────┘  └──────┬───────┘  │  │
    │       ▲             │                │          │  │
    │       │   global_stall, context_pc   │          │  │
    │       │             ▼                ▼          │  │
    │  ┌──────────────────────────┐  ┌───────────┐    │  │
    │  │  4×4 PE array            │  │   Tile    │    │  │
    │  │  ┌──┐┌──┐┌──┐┌──┐        │◄─┤  Memory   │    │  │
    │  │  │00││01││02││03├──►east │  │ 4 banks × │    │  │
    │  │  └──┘└──┘└──┘└──┘        │  │ 4096 words│    │  │
    │  │  ┌──┐┌──┐┌──┐┌──┐        │  └───────────┘    │  │
    │  │  │10││11││12││13├──►east │                   │  │
    │  │  └──┘└──┘└──┘└──┘        │                   │  │
    │  │  ┌──┐┌──┐┌──┐┌──┐        │      ┌──────────┐ │  │
    │  │  │20││21││22││23├──►east │─────►│  Result  │ │  │
    │  │  └──┘└──┘└──┘└──┘        │ east │ FIFO     │ │  │
    │  │  ┌──┐┌──┐┌──┐┌──┐        │ edge │ 4×256    │ │  │
    │  │  │30││31││32││33├──►east │      └────┬─────┘ │  │
    │  │  └──┘└──┘└──┘└──┘        │           │       │  │
    │  └─────▲────────────────────┘           │       │  │
    │        │ west edge from tile mem        │       │  │
    │        │ (broadcast-identical 4 rows)   │       │  │
    │  Each PE has:                            │       │  │
    │   • Config RAM (16 × 64 b, multi-ctx)    │       │  │
    │   • SPM 1024 × 32 b (BRAM, dual-port*)   │       │  │
    │   • RF 16 × 32 b                         │       │  │
    │   • ALU/MAC (40-bit accumulator)         │       │  │
    │   • 5-port router (N/E/S/W/local)        │       │  │
    └──────────────────────────────────────────┼───────┘  │
                                               │          │
                                       RESULT_ROW0..3 ◄───┘
                                       (APB read)

   *dual-port = Port A activation + Port B weight (v2 upgrade)
```

PE coordinate notation: **PE[row][col]** = PE[y][x], PE ID = `y*4 + x`.

---

## 2. Memory Layout

### 2.1 DDR (host-visible)

| Address      | Region                          | Notes |
|--------------|---------------------------------|-------|
| `0x00100000` | DMA staging scratch             | Free for app use |
| `0x00114000` | FC1 SG-DMA chains (0x720 B)     | `CNN_FC1_CHAINS_DDR` |
| `0x00115000` | FC2 SG-DMA chains (0x3E0 B)     | `CNN_FC2_CHAINS_DDR` |
| `0x00220000` | act400 buffer (400 INT32)       | Demo writes this per image |
| `0x00221000` | act64  buffer (64 INT32)        | After FC1+ReLU+quant |
| `cnn_spm_start`| FC1 weights (64 × 400 × 4 B = 100 KB) | Linker symbol |
| `... + 100KB`| FC2 weights (10 ×  64 × 4 B = 2.5 KB) | |

### 2.2 Tile Memory (on-chip, in cgra_top)

```
┌──────────────────── Tile Memory ─────────────────────┐
│ Bank 0 (4096 × 32 b)  ──►  PE row 0 (west edge in)   │
│ Bank 1 (4096 × 32 b)  ──►  PE row 1                  │
│ Bank 2 (4096 × 32 b)  ──►  PE row 2                  │
│ Bank 3 (4096 × 32 b)  ──►  PE row 3                  │
└──────────────────────────────────────────────────────┘
```

**Critical constraint:** Tile memory has **no per-row addressable write**. The
only DMA write mode for row-diversity uses the `0x80000000` broadcast flag,
which writes the **same word to all 4 banks simultaneously**. So all 4 rows
always receive identical west-edge data.

→ This is why FC1 v1 can only compute one neuron per row (4 neurons/group),
even though there are 16 PEs.

### 2.3 PE-local SPM (1024 × 32 b, per PE)

```
spm[0]
spm[1]
  ...
spm[399]    ← FC1 weights (400 INT16 weights, one per word, lower 16b)
  ...
spm[1023]
```

In v1: each col=0 PE (PE0, PE4, PE8, PE12) holds the weights for one neuron.
Cols 1/2/3 SPM is untouched (waste of 12 BRAMs).

---

## 3. The 6 Phases of FC1 Execution

```mermaid
flowchart TD
    A[Boot: build SG-DMA chains in DDR] --> B[Per-inference: tile_preload<br/>activations → tile banks]
    B --> C[Per-group: SPM weight preload<br/>weights → col=0 PE SPMs]
    C --> D[Per-group: ACC_CLR<br/>reset 40-bit accumulator]
    D --> E[Per-group: MAC restore + MAC loop<br/>400 MAC cycles]
    E --> F[Per-group: Readout<br/>PASS0 east chain → RESULT_ROW0..3]
    F --> G{Last group?}
    G -- No  --> C
    G -- Yes --> H[Continue to FC2]
```

For FC1 (400→64): **16 groups × 4 neurons/group** = 64 neurons.

---

## 4. Phase 0 — Boot-Time Chain Build (one-shot)

Called once per boot: `cnn_fc1_build_chains(fc1_w_ddr)` at
[cgra_kernels_cnn.h:250](../07_sw/baremetal/cgra_kernels_cnn.h#L250).

This **writes SG-DMA descriptor tables into DDR** at `CNN_FC1_CHAINS_DDR`
(0x00114000). Layout:

```
+0x000  opword storage (8 × 8 B = 64 B)
+0x020  acc_clr_chain         (8 descs)   — col=0 PEs slot0 → ACC_CLR
+0x0A0  mac_restore_chain     (8 descs)   — col=0 PEs slot0 → MAC
+0x120  readout_chain         (8 descs)   — col=0 PEs slot0 → PASS0(SRC_RF,E)
+0x1A0  init_chain           (24 descs)   — cols 1/2/3 PEs slot0 → PASS0(SRC_W,E)
+0x320  spm_wt_chains        (16 × 4 descs) — group g: load 4 neurons' weights
```

Each chain is a linked list of `cgra_sg_dma_descriptor_t` (16 B each):
`{src, dst, size, next_ptr}`. The DMA engine walks `next_ptr` until it reads
zero (end-of-chain).

**At the end of build_chains:**
1. `init_chain` is fired once → all cols 1/2/3 PEs get `PASS0(SRC_W, ROUTE_E)`
   written to **slot 0** of their config BRAM.
2. **Slot-0 broadcaster** (in `cgra_config_broadcaster`) automatically
   replicates slot 0 → slots 1..15 of the same PE. So those PEs now have the
   relay opword in all 16 context slots.
3. `mac_restore_chain` is fired → col=0 PEs get `MAC(SRC_W, SRC_SPM, imm=0)`
   broadcast across all 16 slots.

→ Array is now armed for FC1.

---

## 5. Phase 1 — Activation Preload (once per inference)

```c
cnn_fc1_tile_preload(ACT400_DDR);
   → cgra_dma(ACT400_DDR, CGRA_TILE_BCAST, 400 * 4);
       // CGRA_TILE_BCAST = 0x90000000  (bit[31]=1 = broadcast)
```

```mermaid
sequenceDiagram
    participant SW as Firmware
    participant CSR as APB CSR
    participant DMA as DMA Engine
    participant Tile as Tile Memory

    SW->>CSR: DMA_SRC = act_ddr (0x00220000)
    SW->>CSR: DMA_DST = 0x90000000   (tile broadcast)
    SW->>CSR: DMA_SIZE = 1600 bytes
    SW->>CSR: DMA_CTRL[0] = 1         (start)
    activate DMA
    loop 400 words
        DMA->>DMA: AXI read 1 word from DDR
        DMA->>Tile: write to bank 0 @ word i
        DMA->>Tile: write to bank 1 @ word i
        DMA->>Tile: write to bank 2 @ word i
        DMA->>Tile: write to bank 3 @ word i
    end
    deactivate DMA
    DMA->>CSR: IRQ_STATUS[0] = 1 (DMA Done)
    SW->>CSR: poll DMA_STATUS until idle
```

**Resulting tile memory state:** bank0..3 each hold `act[0..399]` at words 0..399.
All four rows of the PE array will see the **same** word on their west edge.

---

## 6. Phase 2 — SPM Weight Preload (per group)

For group g = 0:

```c
cgra_sg_dma_start(CNN_FC1_CHAINS_DDR + 0x320 + g*4*16);
```

The 4 descriptors in this chain target:

| desc | src                         | dst                                | size  | next_ptr |
|------|----------------------------|------------------------------------|-------|----------|
| 0    | fc1_w_ddr + 0   * 1600    | `CGRA_SPM_PE_ADDR(0,  0)` = 0x40000000 | 1600 | → desc 1 |
| 1    | fc1_w_ddr + 1   * 1600    | `CGRA_SPM_PE_ADDR(4,  0)` = 0x40004000 | 1600 | → desc 2 |
| 2    | fc1_w_ddr + 2   * 1600    | `CGRA_SPM_PE_ADDR(8,  0)` = 0x40008000 | 1600 | → desc 3 |
| 3    | fc1_w_ddr + 3   * 1600    | `CGRA_SPM_PE_ADDR(12, 0)` = 0x4000C000 | 1600 | 0 (end)  |

**DMA engine decode** ([cgra_dma_engine.sv:472](../00_src/cgra_dma_engine.sv#L472)):
prefix `0x4` → `dst_kind = DST_SPM`. The address bits[15:12] = PE ID, bits[11:2]
= word index. Per beat the engine asserts `spm_write_en_o` and
`spm_write_addr_o` is fanned out in [cgra_top.sv:306–321](../00_src/cgra_top.sv#L306):

```systemverilog
assign dma_spm_we[0]  = dma_spm_raw_en && (dma_spm_pe_id == 4'd0);
assign dma_spm_we[4]  = dma_spm_raw_en && (dma_spm_pe_id == 4'd4);
...
```

→ Each PE's local `spm_mem[]` writes only when `dma_spm_we[id]` is asserted.

After this chain completes:
- PE0  `spm_mem[0..399]` = weights for **neuron 0**
- PE4  `spm_mem[0..399]` = weights for **neuron 1**
- PE8  `spm_mem[0..399]` = weights for **neuron 2**
- PE12 `spm_mem[0..399]` = weights for **neuron 3**

---

## 7. Phase 3 — ACC_CLR (reset accumulators)

```c
cgra_sg_dma_start(base + 0x20);   // 8 descs: HI+LO config write × 4 PEs
cgra_wr(CGRA_CU_PC_END, 2);
cgra_cu_start();
```

**Step A — config write** (8 descs). For each col=0 PE the chain writes a
64-bit opword in two 32-bit beats:

```
desc 0: src = hi_acc (= chains_ddr + 0)   dst = CGRA_PFX_CONFIG | (PE0<<7)
desc 1: src = lo_acc (= chains_ddr + 4)   dst = CGRA_PFX_CONFIG | (PE0<<7) | 4
                                                                       ^bit2 = LO commit
desc 2,3: same for PE4
desc 4,5: same for PE8
desc 6,7: same for PE12
```

Inside `cgra_top` the LO write (bit[2]=1) commits the full 64-bit word to
`config_full_word` and pulses `config_commit_en`
([cgra_top.sv:233–246](../00_src/cgra_top.sv#L233)).
The `cgra_config_broadcaster` then sees this write hit slot 0 and
**auto-replays it into slots 1..15** of the same PE. So slot 0..15 of PE0/4/8/12
now hold `ACC_CLR`.

**Step B — CU run** (3 cycles, PC_END=2). Each PE executes ACC_CLR at PC 0,1,2.
ACC_CLR resets the internal 40-bit `mac_accumulator` to zero.

After this phase: col=0 PE accumulators = 0; col=1/2/3 are unaffected and
still hold their previous `PASS0(SRC_W, E)` config.

---

## 8. Phase 4 — MAC Restore + MAC Loop (the actual compute)

### 8.1 Restore MAC opword to col=0

```c
cgra_sg_dma_start(base + 0xA0);   // mac_restore_chain
```

8 descs write `MAC(SRC_W, SRC_SPM, dst=0, route=0, imm=0)` to slot 0 of
PE0/4/8/12. Slot-0 broadcaster fills slots 1..15. The cols 1/2/3 PEs still
have `PASS0(SRC_W, ROUTE_E)` in all slots from boot.

### 8.2 MAC loop control

```c
cgra_wr(CGRA_LOOP_START,    0);     // hardware loop body PC range
cgra_wr(CGRA_LOOP_END,      15);
cgra_wr(CGRA_LOOP_COUNT,    24);    // 25 passes total (1 + 24 wraps)
cgra_wr(CGRA_CU_PC_END,     15);    // CU runs PC 0..15
cgra_wr(CGRA_TILE_AUTO_INC, 1);
cgra_wr(CGRA_SPM_AUTO_INC,  1);
cgra_cu_start();
```

The Control Unit FSM:
- Drives `context_pc` from 0..15
- On `context_pc == LOOP_END`, decrements `LOOP_COUNT` and wraps to
  `LOOP_START` (one **loop_wrap** event each pass)
- Asserts `cu_busy` until done
- Asserts `done` on FINISH

### 8.3 Per-cycle data flow during MAC

For **PE0 (PE[0][0])** in cycle `k = pass*16 + pc`:

```mermaid
flowchart LR
    subgraph TileMem[Tile Memory]
        T0[bank0 word k]
    end
    subgraph PE0[PE 0,0]
        WIN[data_in_w]
        SPMA[spm_mem<br/>Port A read]
        OP0[operand0_r2 = data_in_w]
        OP1[operand1_r2 = spm_rdata]
        MUL[40-bit multiply]
        ACC[40-bit accumulator]
        SAT[Saturate to INT32]
        RF[RF 0]
    end

    T0 -->|west edge| WIN
    WIN --> OP0
    SPMA -->|spm_addr = pass*16 + pc| OP1
    OP0 --> MUL
    OP1 --> MUL
    MUL --> ACC
    ACC -.feedback.-> ACC
    ACC --> SAT --> RF
```

**Critical address generation** in [cgra_pe.sv:636](../00_src/cgra_pe.sv#L636):

```systemverilog
spm_addr = spm_auto_inc_en_i
           ? (spm_iter_cnt + context_pc)   // auto-inc mode: weight[pass*16+pc]
           : operand1_r2[...]              // legacy mode: addr from operand
```

Where `spm_iter_cnt` increments by 16 on every `loop_wrap` event
([cgra_pe.sv:164–166](../00_src/cgra_pe.sv#L164)).

**Tile memory address** in [cgra_top.sv:546](../00_src/cgra_top.sv#L546):

```systemverilog
bank0_addr = tile_auto_inc_en
             ? {cu_next_tile_offset[6:0], next_context_pc}   // pass*16 + pc
             : {7'd0, next_context_pc};
```

So in cycle `k`, **all four banks return word `k`**, sent identically to all
four rows' `data_in_w`.

### 8.4 Per-cycle data flow for cols 1/2/3 during MAC

PE[r][1..3] are running `PASS0(SRC_W, ROUTE_E)` continuously:

```
data_out_e[r][c] = data_in_w[r][c]    # i.e. just relay west → east
```

Since col=0 PEs have **route_mask = 0** (MAC has no routing in v1), col=1's
west input comes from… col=0's `data_out_e`. But `data_out_e[r][0]` = col=0's
`pe_result` only if route_mask routes east. With MAC having route=0, the east
edge of col=0 is stale/old data — but it doesn't matter for correctness
because the result is stored inside col=0's accumulator/RF, not propagated.

**During the MAC loop, the east chain carries garbage. It only matters during
the readout phase.**

### 8.5 Pipeline timing (3-stage)

```
        ┌─── decode ───┬─── _r ────┬─── _r2 ───┐
cycle k:│ pc=k         │ pc=k-1    │ pc=k-2    │
        │ read SPM     │ multiply  │ accumulate│
        │ read tile    │           │ writeback │
        └──────────────┴───────────┴───────────┘
```

This means the **first 2 MAC results land at cycle 2 and 3, not 0 and 1.**
The result FIFO's `skip_count=12` is calibrated to discard the pipeline
warmup garbage.

### 8.6 Loop wrap cycle (cycle 15 → 0)

When `context_pc` rolls from 15 back to 0:
- `loop_wrap` pulses
- `spm_iter_cnt += 16` → next read is `spm[16]`, `spm[17]`, ...
- `cu_next_tile_offset` advances → tile reads `tile[16]`, `tile[17]`, ...

After 25 wraps:
- 25 passes × 16 cycles = 400 MAC cycles
- PE0's accumulator = Σ act[k] × W_n0[k] for k=0..399 = neuron 0's dot product
- Similarly PE4 / PE8 / PE12 hold neuron 1/2/3.

---

## 9. Phase 5 — Readout (4 neurons → APB)

### 9.1 Switch col=0 to PASS0(SRC_RF)

```c
cgra_sg_dma_start(base + 0x120);   // readout_chain
```

Writes `PASS0(SRC_RF, ROUTE_E)` to slot 0 of PE0/4/8/12. The slot-0
broadcaster fills slots 1..15. Now:

| Col | Opword across all 16 slots |
|-----|----------------------------|
| 0   | `PASS0(SRC_RF, ROUTE_E)` |
| 1,2,3 | `PASS0(SRC_W, ROUTE_E)` (unchanged from boot) |

### 9.2 CU run — east-chain propagation

```c
cgra_wr(CGRA_CU_PC_END, 15);
cgra_cu_start();   // 16 cycles
```

In cycle `k`, every PE executes its current slot's opword. The data flow:

```mermaid
flowchart LR
    subgraph Row0
        P00[PE0,0<br/>PASS0 SRC_RF] -->|east| P01[PE0,1<br/>PASS0 SRC_W]
        P01 -->|east| P02[PE0,2<br/>PASS0 SRC_W]
        P02 -->|east| P03[PE0,3<br/>PASS0 SRC_W]
        P03 -->|east edge| FIFO0[Result FIFO row 0]
    end
    subgraph Row1
        P10[PE1,0] --> P11[PE1,1] --> P12[PE1,2] --> P13[PE1,3] --> FIFO1[row 1]
    end
    subgraph Row2
        P20[PE2,0] --> P21[PE2,1] --> P22[PE2,2] --> P23[PE2,3] --> FIFO2[row 2]
    end
    subgraph Row3
        P30[PE3,0] --> P31[PE3,1] --> P32[PE3,2] --> P33[PE3,3] --> FIFO3[row 3]
    end
```

For PE[r][0]: `alu_result = RF[0]` = the accumulated dot product.
For PE[r][1..3]: `alu_result = data_in_w` = relay east.

After the 3-stage pipeline propagates + 3 hops to traverse cols 0→3, the
result lands on `edge_data_out_e[r]` for the 4 rows.

### 9.3 Result FIFO push

Every cycle that `cu_busy && !global_stall`, [cgra_top.sv:782](../00_src/cgra_top.sv#L782):

```systemverilog
result_push_data[r] <= edge_out_e[r];
result_push_valid   <= pe_enable && !global_stall_r && !cu_soft_reset && cu_busy;
```

Inside [cgra_result_fifo.sv:72](../00_src/cgra_result_fifo.sv#L72) the FIFO
**discards the first 12 pushes** (default `skip_count`) to skip pipeline
warmup transients. The 13th and later valid push entries are written to
BRAM.

Timeline during the 16-cycle readout CU run:

```
cycle  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
push   v   v   v   v   v   v   v   v   v   v   v   v   v   v   v   v
       └──────── skip 12 ────────┘ │   │   │   │
                                   │   │   │   └─ valid sample row 3 ?
                                   │   │   └───── valid sample row 2 ?
                                   │   └───────── valid sample row 1 ?
                                   └───────────── valid sample row 0 ?

(Exact sampling cycle depends on the 3-stage pipeline depth + the 3-hop
 east relay; warmup=12 was calibrated empirically — see CLAUDE.md
 'SPM auto-inc slot boundary asymmetry' note.)
```

After the run finishes, the FIFO **pre-fetch register** holds the head entry
(4 INT32 dot products), exposed at `pop_data[0..3]`.

### 9.4 APB read

```c
result[0] = cgra_rd(CGRA_RESULT_ROW0);  // 0x58
result[1] = cgra_rd(CGRA_RESULT_ROW1);  // 0x5C
result[2] = cgra_rd(CGRA_RESULT_ROW2);  // 0x60
result[3] = cgra_rd(CGRA_RESULT_ROW3);  // 0x64
```

[cgra_apb_csr.sv:379–382](../00_src/cgra_apb_csr.sv#L379):

```systemverilog
8'h58: prdata = result_fifo_pop_data_i[0];
8'h5C: prdata = result_fifo_pop_data_i[1];
8'h60: prdata = result_fifo_pop_data_i[2];
8'h64: prdata = result_fifo_pop_data_i[3];
```

These are **pure reads of the pre-fetch register**. No pop occurs (pop is
on write to ADDR_RESULT_POP=0x88, not used by FC kernels).

For FC1 group 0: `result[0..3] = [dot(act, W_0), dot(act, W_1), dot(act, W_2), dot(act, W_3)]`.

---

## 10. End-to-End Cycle Budget (one inference)

```
┌─────────────────────────────────────────────────────────────┐
│  FC1 (400 → 64): 16 groups                                  │
│                                                              │
│  Phase 1: act tile_preload      ~ 1700 cycles (1 DMA)        │
│                                                              │
│  Per group (× 16):                                           │
│    Phase 2: SPM wt preload       ~ 6500 cyc (4 desc × 400 W) │
│    Phase 3: ACC_CLR + CU run     ~  200 cyc                  │
│    Phase 4: MAC restore + MAC loop                           │
│             - chain write           ~ 80 cyc                 │
│             - 400-cycle MAC loop    400 cyc                  │
│             - LOOP overhead         ~ 30 cyc                 │
│    Phase 5: Readout SG-DMA + CU  ~ 100 cyc                   │
│                                                              │
│  Total/group: ~7300 cyc → 16 × 7300 = ~117k cyc              │
│  At 50 MHz: ~2.34 ms for FC1                                 │
└─────────────────────────────────────────────────────────────┘
```

(Phase 2 dominates because each col=0 PE gets a full 1600-byte DMA hit.)

---

## 11. Why Only 4 of 16 PEs Compute (v1 Constraint)

```mermaid
flowchart TD
    Q[Why can't all 16 PEs MAC in parallel?] --> A1[Single SPM read port<br/>per PE in v1]
    Q --> A2[Tile memory broadcast-only<br/>no per-row addressable write]

    A1 --> R1[operand0 = SRC_W = tile word<br/>operand1 = SRC_SPM = weight<br/>One MAC needs 1 tile read + 1 SPM read,<br/>but tile word is identical across rows]

    A2 --> R2[Cols 1/2/3 PEs receive col=0's east output via SRC_W —<br/>not an independent activation feed,<br/>so they cannot do useful per-PE MAC]

    R1 --> SOL[v2 fix: add SPM Port B + SPM_BCAST DMA<br/>→ operand0 = SPM act, operand1 = SPM weight<br/>→ all 16 PEs MAC independently]
    R2 --> SOL
```

---

## 12. Summary Table — Single FC1 Group at a Glance

| Step | Actor       | DDR addr             | CGRA target                  | Purpose |
|------|-------------|----------------------|------------------------------|---------|
| 1    | DMA (1×)    | act_ddr              | tile bcast (0x90000000)      | Load 400 act → all 4 banks |
| 2    | SG-DMA chain| fc1_w_ddr + n*1600  | SPM of PE{0,4,8,12}          | Load 4 neurons' weights |
| 3a   | SG-DMA chain| chains+0x20         | CONFIG slot 0 of PE{0,4,8,12}| Write ACC_CLR (broadcast 0→15) |
| 3b   | CU          | —                    | run 3 cycles                 | Clear accumulators |
| 4a   | SG-DMA chain| chains+0xA0         | CONFIG slot 0                | Write MAC opword |
| 4b   | CU          | —                    | LOOP_COUNT=24, PC_END=15     | 400 MAC cycles |
| 5a   | SG-DMA chain| chains+0x120        | CONFIG slot 0                | Write PASS0(SRC_RF,E) |
| 5b   | CU          | —                    | PC_END=15                    | East-chain readout |
| 6    | APB read    | —                    | 0x58/5C/60/64                | result[0..3] |

---

## 13. Signal-Level Reference

| Signal                       | Where defined                       | Meaning |
|------------------------------|-------------------------------------|---------|
| `context_pc[3:0]`            | cgra_control_unit.sv                | Current slot 0..15 |
| `next_context_pc[3:0]`       | cgra_top.sv                         | One ahead, for tile prefetch |
| `global_stall`               | cgra_control_unit.sv                | FIFO full → halt CU |
| `loop_wrap`                  | cgra_control_unit.sv                | Pulse on PC=LOOP_END → LOOP_START |
| `spm_iter_cnt[9:0]`          | cgra_pe.sv:156                      | += 16 per loop_wrap |
| `spm_addr` (Port A)          | cgra_pe.sv:636                      | `iter + pc` or operand1_r2 |
| `spm_addr2` (Port B, v2)     | cgra_pe.sv:642                      | `imm + iter + pc` |
| `data_in_w[row]`             | cgra_array.sv                       | Tile bank `row` rdata |
| `edge_out_e[row]`            | cgra_array.sv                       | PE[row][3] east output |
| `result_push_data[row]`      | cgra_top.sv:778                     | Latched east edge |
| `result_fifo_pop_data[row]`  | cgra_result_fifo.sv:157             | Pre-fetched head |
| `dma_spm_we[16]`             | cgra_top.sv:306                     | Per-PE SPM write strobe |

---

## 14. Putting It All Together — One Diagram

```mermaid
sequenceDiagram
    autonumber
    participant SW as Firmware
    participant CSR as APB CSR
    participant DMA as DMA Engine
    participant Tile as Tile Memory
    participant Cfg as Config Broadcaster
    participant CU as Control Unit
    participant PE0 as PE col=0 PEs
    participant PE1 as PE cols 1-3
    participant FIFO as Result FIFO

    Note over SW,FIFO: ===== Phase 1: Activation Preload (once/inference) =====
    SW->>CSR: DMA SRC=act_ddr DST=0x90000000 SIZE=1600
    SW->>CSR: DMA_CTRL[0]=1
    DMA->>Tile: 400 words × bcast to banks 0..3
    DMA-->>SW: IRQ DMA Done

    loop For each group g = 0..15
        Note over SW,FIFO: ===== Phase 2: SPM Weight Preload =====
        SW->>CSR: DMA_DESC_HEAD=chains+0x320+g*64
        SW->>CSR: DMA_CTRL[1]=1   (SG-DMA start)
        DMA->>PE0: spm_mem[0..399] = W[neuron g*4+r]
        DMA-->>SW: IRQ DMA Done

        Note over SW,FIFO: ===== Phase 3: ACC_CLR =====
        SW->>CSR: DMA_DESC_HEAD=chains+0x20
        SW->>CSR: DMA_CTRL[1]=1
        DMA->>Cfg: write slot 0 (HI then LO commits)
        Cfg->>PE0: broadcast ACC_CLR → slots 0..15
        DMA-->>SW: IRQ DMA Done
        SW->>CSR: CU_CTRL[0]=1, PC_END=2
        CU->>PE0: drive context_pc 0..2
        PE0->>PE0: accumulator := 0

        Note over SW,FIFO: ===== Phase 4: MAC Restore + MAC Loop =====
        SW->>CSR: DMA_DESC_HEAD=chains+0xA0
        SW->>CSR: DMA_CTRL[1]=1
        DMA->>Cfg: MAC opword
        Cfg->>PE0: broadcast MAC → slots 0..15

        SW->>CSR: LOOP_START=0 LOOP_END=15 LOOP_COUNT=24
        SW->>CSR: TILE_AUTO_INC=1 SPM_AUTO_INC=1
        SW->>CSR: CU_CTRL[0]=1
        loop 25 passes × 16 cycles
            CU->>Tile: tile_addr = {offset[6:0], pc}
            Tile->>PE0: data_in_w = act[k]
            CU->>PE0: spm_addr = iter + pc → weight[k]
            PE0->>PE0: accumulator += act[k] × W[k]
        end
        CU-->>SW: cu_done

        Note over SW,FIFO: ===== Phase 5: Readout =====
        SW->>CSR: DMA_DESC_HEAD=chains+0x120
        SW->>CSR: DMA_CTRL[1]=1
        DMA->>Cfg: PASS0(SRC_RF,E) opword
        Cfg->>PE0: broadcast PASS0 → slots 0..15

        SW->>CSR: PC_END=15, CU_CTRL[0]=1
        loop 16 cycles
            PE0->>PE1: east edge = RF[0] (dot product)
            PE1->>FIFO: relay east → east edge → push
        end
        FIFO->>FIFO: skip first 12, capture valid sample
        CU-->>SW: cu_done

        Note over SW,FIFO: ===== Phase 6: APB Read =====
        SW->>CSR: read RESULT_ROW0..3
        CSR-->>SW: 4 × INT32 dot products
    end

    Note over SW,FIFO: 16 groups × 4 neurons = 64 neurons total → FC1 complete
```

---

## 15. Key Files

| File                                          | Role                       |
|-----------------------------------------------|----------------------------|
| [00_src/cgra_top.sv](../00_src/cgra_top.sv)               | Top-level integration, DMA routing, result FIFO push |
| [00_src/cgra_array.sv](../00_src/cgra_array.sv)           | 4×4 mesh, per-tile inputs |
| [00_src/cgra_tile.sv](../00_src/cgra_tile.sv)             | One PE + broadcast outputs |
| [00_src/cgra_pe.sv](../00_src/cgra_pe.sv)                 | Compute core, SPM, RF, pipeline |
| [00_src/cgra_dma_engine.sv](../00_src/cgra_dma_engine.sv) | AXI master, 2D, SG-DMA, prefix decode |
| [00_src/cgra_control_unit.sv](../00_src/cgra_control_unit.sv) | FSM, PC, hardware loops |
| [00_src/cgra_result_fifo.sv](../00_src/cgra_result_fifo.sv) | 4×256 east-edge FIFO with warmup skip |
| [00_src/cgra_apb_csr.sv](../00_src/cgra_apb_csr.sv)       | 30-register APB interface |
| [00_src/cgra_config_broadcaster.sv](../00_src/cgra_config_broadcaster.sv) | Slot-0 → slots 1..15 auto-fill |
| [00_src/cgra_tile_memory.sv](../00_src/cgra_tile_memory.sv) | 4-bank tile memory |
| [07_sw/baremetal/cgra_kernels_cnn.h](../07_sw/baremetal/cgra_kernels_cnn.h) | FC1/FC2 v1 kernel |
| [07_sw/baremetal/cgra.h](../07_sw/baremetal/cgra.h)       | ISA, register map, DMA helpers |
