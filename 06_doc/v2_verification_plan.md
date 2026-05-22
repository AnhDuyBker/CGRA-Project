# Verify V2 (16-PE FC) trên Testbench — Plan Cụ Thể

> Mục tiêu: chứng minh các RTL changes ở session trước không phá v1 và
> implement đúng v2. Không cần FPGA — chỉ chạy `make sim` (Xcelium).

---

## 1. Strategy — 3 Lớp Verification

```
Lớp 1: Unit  — Mỗi feature mới riêng lẻ (5-10 phút sim mỗi test)
   ├── V2_U1: SRC_SPM2 operand mux đọc đúng spm_addr2
   ├── V2_U2: SPM dual-port không xung đột Port A và Port B
   ├── V2_U3: DMA prefix 0x5 broadcast ghi cùng word vào 16 SPM
   └── V2_U4: Non-regression — prefix 0x4 vẫn ghi per-PE đúng
       
Lớp 2: Integration — Kernel mini (1-2 group FC v2 với data nhỏ)
   ├── V2_I1: 1 PE làm 16-tap dot product với SRC_SPM × SRC_SPM2
   └── V2_I2: 16 PE đồng thời, mỗi PE tính 1 neuron, readout 4 cột
       
Lớp 3: End-to-end — FC v2 đầy đủ (400→64), bit-exact so v1
   └── V2_E1: So sánh argmax FC1 v2 vs v1 trên fixture
```

Lớp 1 phải pass 100% trước khi lên Lớp 2; Lớp 2 trước Lớp 3.

---

## 2. Setup Bắt Buộc (Trước Khi Viết Test)

### 2.1 Thêm SRC_SPM2 vào TB defs

[01_bench/include/tb_defs.svh:317](../01_bench/include/tb_defs.svh#L317)

```systemverilog
localparam logic [3:0] SRC_SPM      = 4'd5;
localparam logic [3:0] SRC_IMM      = 4'd6;
localparam logic [3:0] SRC_SPM2     = 4'd7;   // ← thêm dòng này (v2)
```

### 2.2 Thêm DMA prefix constant

[01_bench/include/tb_defs.svh](../01_bench/include/tb_defs.svh) — gần các
prefix khác (tile=0x1, config=0x2, SPM=0x4):

```systemverilog
localparam logic [31:0] DMA_PFX_SPM        = 32'h4000_0000;
localparam logic [31:0] DMA_PFX_SPM_BCAST  = 32'h5000_0000;  // ← v2
```

### 2.3 Helper task: write SPM cho 1 PE qua DMA

(Nếu chưa có sẵn — model theo cnn_k_send_spm trong tb_suite_cnn_kernel.svh)

```systemverilog
task automatic v2_dma_load_spm_pe(
    input bit [3:0]  pe_id,
    input bit [9:0]  start_word,
    input logic [31:0] src_ddr,
    input int        n_words);
    logic [31:0] dst;
    dst = DMA_PFX_SPM | ({28'd0, pe_id} << 12) | ({22'd0, start_word} << 2);
    apb_write(ADDR_DMA_SRC,  src_ddr);
    apb_write(ADDR_DMA_DST,  dst);
    apb_write(ADDR_DMA_SIZE, n_words * 4);
    apb_write(ADDR_DMA_CTRL, 32'd1);
    wait_dma_done(100000);
endtask
```

### 2.4 Helper task: SPM broadcast write (v2)

```systemverilog
task automatic v2_dma_load_spm_bcast(
    input bit [9:0]  start_word,
    input logic [31:0] src_ddr,
    input int        n_words);
    logic [31:0] dst;
    dst = DMA_PFX_SPM_BCAST | ({22'd0, start_word} << 2);
    apb_write(ADDR_DMA_SRC,  src_ddr);
    apb_write(ADDR_DMA_DST,  dst);
    apb_write(ADDR_DMA_SIZE, n_words * 4);
    apb_write(ADDR_DMA_CTRL, 32'd1);
    wait_dma_done(100000);
endtask
```

---

## 3. Lớp 1 — Unit Tests

### V2_U1 — SRC_SPM2 đọc đúng địa chỉ Port B

**Mục tiêu:** chứng minh khi `src1_sel=7` (SRC_SPM2), PE đọc giá trị từ
`spm_mem[spm_addr2]` chứ không phải `spm_mem[spm_addr]`.

**Đặt dữ liệu phân biệt rõ:**
- spm[0..15] = 100, 101, 102, ..., 115  (Port A range)
- spm[512..527] = 200, 201, 202, ..., 215 (Port B range)

**Config PE0 slot k:** `MAC(SRC_SPM, SRC_SPM2, dst=0, route=0, imm=512)`
**SPM_AUTO_INC=1, LOOP_COUNT=0** → 1 pass × 16 cycles.

**Expected:** sau 16 MAC + 1 readout PASS0(SRC_RF, E):
```
RESULT_ROW0 = Σ_{k=0..15} spm[k] × spm[512+k]
            = Σ_{k=0..15} (100+k) × (200+k)
            = 100·200 + 101·201 + ... + 115·215
            = 20000 + 20301 + 20604 + ... + 24725
            = 359480   (theo công thức)
```

(Tính tay hoặc bằng Python: `sum((100+k)*(200+k) for k in range(16))`)

**Pseudocode test:**

```systemverilog
task automatic test_v2_u1_src_spm2();
    int golden;
    logic [31:0] result;
    // 1. Set up DDR with spm Port A and Port B data
    write_ddr_int32(SRC_A_DDR + i*4, 100+i)  for i=0..15;
    write_ddr_int32(SRC_B_DDR + i*4, 200+i)  for i=0..15;
    
    // 2. Load Port A range to PE0 spm[0..15]
    v2_dma_load_spm_pe(4'd0, 10'd0, SRC_A_DDR, 16);
    
    // 3. Load Port B range to PE0 spm[512..527]
    v2_dma_load_spm_pe(4'd0, 10'd512, SRC_B_DDR, 16);
    
    // 4. Configure PE0: MAC(SRC_SPM, SRC_SPM2, imm=512)
    cfg = build_pe_config(OP_MAC, SRC_SPM, SRC_SPM2, 4'd0, ROUTE_NONE, 16'd512);
    cnn_k_fill_pe_all_slots(4'd0, cfg);
    
    // 5. ACC_CLR
    cnn_k_acc_clr(4'd0, cfg);
    
    // 6. MAC loop
    apb_write(ADDR_LOOP_START, 0);
    apb_write(ADDR_LOOP_END,   15);
    apb_write(ADDR_LOOP_COUNT, 0);
    apb_write(ADDR_CU_PC_END,  15);
    apb_write(ADDR_SPM_AUTO_INC, 1);
    apb_write(ADDR_CU_CTRL, 1);
    wait_cu_done(100000);
    apb_write(ADDR_SPM_AUTO_INC, 0);
    
    // 7. Readout
    cnn_k_readout_rows(4'b0001, row);
    
    // 8. Check
    golden = 359480;  // computed offline
    `CHECK_EQ(row[0], golden, "V2_U1: SRC_SPM2 dot product")
endtask
```

### V2_U2 — Dual-port không xung đột

**Mục tiêu:** cùng cycle, Port A và Port B đọc các địa chỉ KHÁC NHAU phải
trả về giá trị ĐÚNG cho từng port, không ảnh hưởng nhau.

**Sub-test V2_U2.a:** spm[0..15] và spm[100..115] với data overlap về giá
trị (cùng 0..15) → nếu Port B bị lấy lẫn vào Port A, dấu hiệu là cùng giá
trị (kết quả khác golden).

**Sub-test V2_U2.b:** thiết lập spm[k] = -1 (0xFFFFFFFF), spm[512+k] = 1 →
nếu mux bị nhầm port, kết quả sẽ là cộng tích cực thay vì tiêu cực.

Cùng pattern test với V2_U1 nhưng data khác.

### V2_U3 — DMA Broadcast prefix 0x5 ghi cùng word vào 16 PE

**Mục tiêu:** chứng minh `cgra_dma_engine` route prefix `0x5` như DST_SPM,
và `cgra_top` decode `dma_spm_bcast_en` đúng → tất cả 16 PE đều có spm[k]
giống nhau sau DMA.

**Pseudocode:**

```systemverilog
task automatic test_v2_u3_spm_bcast();
    logic [31:0] row [0:3];
    // 1. Write pattern to DDR: ddr[0..3] = 0xAAAA0001, 0xAAAA0002, ...
    write_ddr_int32(SRC_DDR + 0, 32'hAAAA_0001);
    write_ddr_int32(SRC_DDR + 4, 32'hAAAA_0002);
    write_ddr_int32(SRC_DDR + 8, 32'hAAAA_0003);
    write_ddr_int32(SRC_DDR + 12, 32'hAAAA_0004);
    
    // 2. Broadcast 4 words to ALL 16 PEs at spm[0..3]
    v2_dma_load_spm_bcast(10'd0, SRC_DDR, 4);
    
    // 3. Verify by reading back via PE compute:
    //    For each PE i ∈ {0..15}, configure to do PASS0(SRC_SPM, ROUTE_E)
    //    with auto-inc reading spm[0..3], chain east, sample RESULT_ROW
    //
    //    Easier: configure all 16 PEs to do MAC(SRC_SPM, SRC_IMM=1) so
    //    accumulator = sum(spm[0..3]) = 0xAAAA0001 + ... + 0xAAAA0004
    //                                  = 0x2AAA8000A (40-bit)
    //                                  → saturate to 32-bit 0x7FFFFFFF
    //    (use smaller values to avoid saturation issue)
    //
    //    Use values 1,2,3,4 instead, expected sum = 10 per PE.
    
    // 4. Run kernel for each of 4 readout columns
    // 5. Check that ALL 16 PE accumulators = 10
endtask
```

**Test ngược (V2_U3_neg):** dùng prefix `0x4` với pe_id=5 → chỉ PE5 có data,
các PE khác spm[0..3] vẫn = 0. Bảo đảm logic AND `(dma_spm_pe_id == i)`
không bị bypass khi broadcast off.

### V2_U4 — Backward Compat (Non-Regression)

**Mục tiêu:** mọi code v1 (dùng OP_MAC + SRC_W + SRC_SPM + imm=0) vẫn ra
kết quả ĐÚNG sau khi sửa `spm_addr` formula.

**Cách:** chạy lại tất cả test cases hiện có trong `tb_suite_cnn_kernel.svh`
(CK01..CK14, CK23..CK25). Nếu pass → spm_addr formula mới
(`spm_iter_cnt + context_pc` thay cho cũ) không phá v1 vì v1 luôn có imm=0.

```bash
make sim   # tất cả ~9148 tests phải pass
```

---

## 4. Lớp 2 — Integration Tests

### V2_I1 — 1 PE Làm 16-Tap Dot Product (SPM × SPM)

**Mục tiêu:** chứng minh "1 PE có thể làm MAC từ 2 vùng SPM khác nhau". Đây
là khả năng mới chính của v2.

- spm[0..15] = activations (16 values)
- spm[512..527] = weights (16 values)
- 1 PE MAC(SRC_SPM, SRC_SPM2, imm=512), LOOP_COUNT=0
- Result = Σ act[k] × wt[k]

Đã viết template ở V2_U1 — đây là cùng test với scale lớn hơn (32 hoặc 64
taps). LOOP_COUNT=1 → 2 passes × 16 = 32 MACs.

### V2_I2 — 16 PE Đồng Thời (Mini-FC, 16 Output Neurons)

**Đây là test then chốt — mini version của FC v2.**

**Setup:**
- 16 activations (N=16), 16 neurons (output=16) → mỗi PE tính 1 neuron
- act DDR: 16 INT32 values
- wt DDR: 16 × 16 INT16 values = 256 words (neuron-major)

**Steps:**

```systemverilog
task automatic test_v2_i2_mini_fc();
    int pe, k;
    logic [31:0] golden [0:15];
    logic [31:0] row [0:3];
    int32_t acc;
    
    // 1. Generate activations và weights ngẫu nhiên
    for (k = 0; k < 16; k++) write_ddr_int32(ACT_DDR + k*4, $random & 16'hFFFF);
    for (pe = 0; pe < 16; pe++)
        for (k = 0; k < 16; k++)
            write_ddr_int32(WT_DDR + pe*16*4 + k*4, $random & 16'hFFFF);
    
    // 2. Compute golden (Σ act[k] × wt[pe][k] for each PE)
    for (pe = 0; pe < 16; pe++) begin
        acc = 0;
        for (k = 0; k < 16; k++) acc += act[k] * wt[pe][k];
        golden[pe] = acc;
    end
    
    // 3. Load activations: BROADCAST tới all 16 PE spm[0..15]
    v2_dma_load_spm_bcast(10'd0, ACT_DDR, 16);
    
    // 4. Load weights: per-PE tới spm[512..527]
    for (pe = 0; pe < 16; pe++)
        v2_dma_load_spm_pe(4'(pe), 10'd512, WT_DDR + pe*16*4, 16);
    
    // 5. Configure ALL 16 PEs: MAC(SRC_SPM, SRC_SPM2, imm=512)
    cfg = build_pe_config(OP_MAC, SRC_SPM, SRC_SPM2, 4'd0, ROUTE_NONE, 16'd512);
    for (pe = 0; pe < 16; pe++) cnn_k_fill_pe_all_slots(4'(pe), cfg);
    
    // 6. ACC_CLR all 16 PEs
    clr = build_pe_config(OP_ACC_CLR, 0, 0, 0, 0, 0);
    for (pe = 0; pe < 16; pe++) config_pe(4'(pe), 4'd0, clr);
    apb_write(ADDR_CU_PC_END, 0);
    apb_write(ADDR_CU_CTRL, 1); wait_cu_done(1000);
    
    // 7. Restore MAC config
    for (pe = 0; pe < 16; pe++) cnn_k_fill_pe_all_slots(4'(pe), cfg);
    
    // 8. MAC loop (1 pass × 16 slots = 16 MACs)
    apb_write(ADDR_LOOP_COUNT, 0);
    apb_write(ADDR_CU_PC_END, 15);
    apb_write(ADDR_SPM_AUTO_INC, 1);
    apb_write(ADDR_CU_CTRL, 1); wait_cu_done(10000);
    apb_write(ADDR_SPM_AUTO_INC, 0);
    
    // 9. Readout từng cột c = 0..3
    for (c = 0; c < 4; c++) begin
        // Set col=c PEs to PASS0(SRC_RF, ROUTE_E)
        pass_rf = build_pe_config(OP_PASS0, SRC_RF, 0, 0, ROUTE_EAST, 0);
        for (r = 0; r < 4; r++) cnn_k_fill_pe_all_slots(4'(r*4 + c), pass_rf);
        
        // Set other cols to PASS0(SRC_W, ROUTE_E)  
        pass_we = build_pe_config(OP_PASS0, SRC_WEST, 0, 0, ROUTE_EAST, 0);
        for (cc = 0; cc < 4; cc++) begin
            if (cc != c)
                for (r = 0; r < 4; r++) cnn_k_fill_pe_all_slots(4'(r*4 + cc), pass_we);
        end
        
        // Run readout CU
        apb_write(ADDR_CU_PC_END, 15);
        apb_write(ADDR_CU_CTRL, 1); wait_cu_done(1000);
        
        // Read RESULT_ROW0..3
        apb_read(ADDR_RESULT_ROW0, row[0]);
        apb_read(ADDR_RESULT_ROW1, row[1]);
        apb_read(ADDR_RESULT_ROW2, row[2]);
        apb_read(ADDR_RESULT_ROW3, row[3]);
        
        // Check against golden
        for (r = 0; r < 4; r++) begin
            pe_id = r*4 + c;
            `CHECK_EQ(row[r], golden[pe_id], $sformatf("V2_I2 PE[%0d] col=%0d", pe_id, c))
        end
    end
endtask
```

**Đây là test quan trọng nhất** — nó verify toàn bộ pipeline v2:
- SPM broadcast (act) ✓
- SPM per-PE (wt) ✓
- 16 PE MAC song song ✓
- 4-column readout ✓
- Bit-exact với golden ✓

Nếu V2_I2 pass thì v2 RTL coi như xong.

---

## 5. Lớp 3 — End-to-End với MNIST Fixture

### V2_E1 — Full FC1 (400→64) Bit-Exact vs v1

**Mục tiêu:** chạy cả FC1 v1 và FC1 v2 trên cùng activations + weights, so
sánh argmax neuron. Phải KHỚP 100%.

Lý do: cùng dot product mathematically → cùng kết quả bit-exact (trừ
saturation edge cases).

**Cách thực hiện:** tạo `tb_suite_fc_v2_e2e.svh` mà:
1. Load fixture từ `mnist_smoke_fixture.h` (1 ảnh) — đã có ở
   `07_sw/cnn_eval/emit_smoke_fixture.py`
2. Convert activations + weights sang format `$readmemh` mà TB load được
3. Chạy v1 path, lưu fc1_out_v1[64]
4. Reset, chạy v2 path, lưu fc1_out_v2[64]
5. So sánh: argmax phải giống, hoặc bit-exact nếu không saturation

Test này cần ~1500 cycles simulation, ~10-20 phút wall time.

---

## 6. Coverage Cần Thêm

[tb_coverage.svh](../01_bench/include/tb_coverage.svh) — thêm covergroup:

```systemverilog
covergroup cg_pe_isa_v2 @(posedge clk iff cu_busy);
    src0_sel: coverpoint src0_sel { bins all[] = {[0:7]}; }
    src1_sel: coverpoint src1_sel { bins all[] = {[0:7]}; }
    src1_spm2: coverpoint (src1_sel == 4'd7) { bins yes = {1}; }
    // Cross: SRC_SPM × SRC_SPM2 trong cùng instruction
    spm_dual: cross src0_sel, src1_sel {
        bins dual_port = binsof(src0_sel) intersect {4'd5} &&
                         binsof(src1_sel) intersect {4'd7};
    }
endgroup
```

Và covergroup DMA broadcast:

```systemverilog
covergroup cg_dma_prefix @(posedge clk iff cfg_start);
    dst_pfx: coverpoint cfg_dst[31:28] {
        bins axi   = {4'h0};
        bins tile  = {4'h1, 4'h8, 4'h9};
        bins cfg   = {4'h2};
        bins spm   = {4'h4};
        bins spm_b = {4'h5};   // ← v2
    }
endgroup
```

---

## 7. Lệnh Chạy

```bash
# Chỉ chạy unit tests của v2 (nhanh, sanity)
make sim SEED=42 TESTS=V2_U1,V2_U2,V2_U3,V2_U4

# Chạy đầy đủ với coverage
make cov SEED=42 COV_TEST=v2_full

# Xem cov report
make cov_report

# Wave debug khi fail
make gui SEED=42 TESTS=V2_I2
```

Trong SimVision, các signal cần track:
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.spm_addr`
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.spm_addr2`
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.spm_rdata`
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.spm_rdata2`
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.operand0_r2`
- `u_dut.u_array.row[0].col[0].u_tile.u_pe.operand1_r2`
- `u_dut.dma_spm_bcast_en`
- `u_dut.dma_spm_we[15:0]`

---

## 8. Checklist Hoàn Thành Verification

- [ ] **V2_U1** SRC_SPM2 đọc đúng spm_addr2 — PASS
- [ ] **V2_U2** Dual-port không xung đột — PASS
- [ ] **V2_U3** DMA prefix 0x5 broadcast — PASS
- [ ] **V2_U4** Backward compat (toàn bộ tb_suite_cnn_kernel pass) — PASS
- [ ] **V2_I1** 1 PE 16-tap dot product — PASS
- [ ] **V2_I2** 16 PE song song mini-FC — PASS
- [ ] **V2_E1** End-to-end FC1 vs v1 — PASS
- [ ] **Coverage** ≥ 95% pe_isa_v2 & dma_prefix — PASS

Sau khi tất cả PASS → an toàn sang Vivado synth + bitstream + FPGA test.

---

## 9. Files Cần Tạo

| File | Mục đích | Effort |
|---|---|---|
| `01_bench/include/tb_suite_v2_unit.svh` | V2_U1..U4 | ~200 LOC |
| `01_bench/include/tb_suite_v2_integ.svh` | V2_I1, V2_I2 | ~300 LOC |
| `01_bench/include/tb_suite_v2_e2e.svh` | V2_E1 | ~150 LOC + fixture |
| `01_bench/tb_top.sv` (sửa) | Include 3 file mới + thêm vào test list | ~10 LOC |
| `01_bench/include/tb_defs.svh` (sửa) | Thêm SRC_SPM2, DMA_PFX_SPM_BCAST | ~5 LOC |
| `01_bench/include/tb_coverage.svh` (sửa) | Coverage v2 | ~30 LOC |

Tổng: ~700 LOC TB code mới, có thể viết trong 1 ngày.

---

## 10. Bắt Đầu Từ Đâu

**Ngày 1 (priority):**
1. Sửa `tb_defs.svh` thêm SRC_SPM2 + DMA_PFX_SPM_BCAST
2. Viết `tb_suite_v2_unit.svh` với V2_U1 thôi
3. `make sim TESTS=V2_U1` — debug đến khi pass
4. Nếu V2_U1 fail → debug RTL spm_addr2 formula trong cgra_pe.sv

**Ngày 2:**
1. Thêm V2_U2..U4
2. `make sim` toàn bộ — đảm bảo ~9148 tests cũ vẫn pass (V2_U4 regression)

**Ngày 3:**
1. V2_I1, V2_I2 (mini-FC 16 PE)
2. Đây là milestone — nếu V2_I2 pass, v2 RTL về cơ bản đúng

**Ngày 4 (optional, nếu cần silicon-ready):**
1. V2_E1 end-to-end với MNIST fixture
2. Coverage analysis

Total: 3-4 ngày để verify xong toàn bộ v2 RTL.
