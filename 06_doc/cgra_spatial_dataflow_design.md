# CGRA Spatial Dataflow Design — Hướng Tới CGRA "Thực Sự"

> **Mục tiêu.** Thay vì 16 PE chạy cùng một opcode SIMD, dùng **mỗi PE một
> opcode khác nhau** và **routing N/E/S/W giữa các PE** để map một **Data Flow
> Graph (DFG)** lên array. Đây mới là CGRA đúng nghĩa.
>
> **Tin tốt:** RTL hiện tại **đã hỗ trợ đầy đủ** mô hình này. Chỉ cần firmware
> framework — **không cần đổi RTL.**

---

## 1. Phần Cứng Hỗ Trợ Gì (Đã Có Sẵn)

| Khả năng | Có sẵn? | File | Ghi chú |
|---|---|---|---|
| Mỗi PE có config độc lập | ✓ | [cgra_pe.sv:108](../00_src/cgra_pe.sv#L108) `active_config` đọc từ BRAM riêng từng PE |
| Mỗi PE có 16 context slots | ✓ | Config BRAM 16×64b, indexed bởi `context_pc` |
| Mỗi PE có routing N/E/S/W riêng | ✓ | `route_mask[3:0]` trong opword bits[21:18] |
| Đọc dữ liệu từ neighbor | ✓ | `SRC_N=1, E=2, S=3, W=4` — operand mux [cgra_pe.sv:224](../00_src/cgra_pe.sv#L224) |
| 21 opcode khác nhau | ✓ | ADD, SUB, MUL, MAC, ALU, PASS0, PASS1, CMP, LIF, RELU, MAX, … |
| Đồng bộ lockstep | ✓ | Tất cả PE chia sẻ `context_pc` từ Control Unit |
| SPM dual-port (sau v2 fix) | ✓ | Port A activation + Port B weight |
| DMA per-PE SPM load | ✓ | Prefix `0x4xxxxxxx` với `pe_id` ở bits[15:12] |
| DMA broadcast SPM (sau v2 fix) | ✓ | Prefix `0x5xxxxxxx` (ghi tất cả 16 PE cùng word) |

### Phát hiện quan trọng từ RTL

**Mọi PE luôn broadcast `pe_result` ra cả 4 hướng** (chỉ `valid_out_*` bị
gate bởi `route_mask`):

```systemverilog
// cgra_pe.sv:665
assign data_out     = alu_result;        // 1 bus duy nhất
assign valid_out_n  = output_valid && route_mask_r2[3];
assign valid_out_e  = output_valid && route_mask_r2[2];
// ...
```

Và trong [cgra_tile.sv:103](../00_src/cgra_tile.sv#L103):
```systemverilog
assign data_out_n = pe_result;
assign data_out_e = pe_result;
assign data_out_s = pe_result;
assign data_out_w = pe_result;
```

→ **PE neighbor luôn nhìn thấy data**, không cần lo về `valid` cho operand
read. Routing chỉ ảnh hưởng tới các path có check valid (tile mem writeback,
edge FIFO push). Đối với inter-PE compute, dữ liệu LUÔN sẵn sàng.

→ Đây là điểm rất thuận lợi cho spatial DFG mapping.

---

## 2. Ràng Buộc Cần Hiểu

### 2.1 Pipeline 3 tầng → độ trễ 2 chu kỳ

[cgra_pe.sv:251–476](../00_src/cgra_pe.sv#L251)

```
slot k     slot k+1    slot k+2
─────────  ─────────  ─────────
decode     _r          _r2 + saturate
read SPM   multiply    accumulate
read west            → alu_result
                     → pe_result (combinational)
```

→ Operand bạn issue ở slot k tạo ra `pe_result` ở **cuối slot k+2**.

→ PE downstream (đọc `data_in_w` từ PE upstream) thấy kết quả slot-k của
upstream tại **slot k+2** của chính nó.

### 2.2 Tile memory broadcast-only

Tất cả 4 row đều nhận **cùng 1 word** trên `data_in_w` khi đọc tile memory.
Muốn 4 row có dữ liệu khác nhau → phải load qua SPM (dùng prefix `0x4` per-PE).

### 2.3 Lockstep PC

Tất cả 16 PE thực thi cùng một slot `context_pc` mỗi chu kỳ. Không có
"per-PE PC". Nhưng OK — mỗi PE có config riêng cho slot đó.

### 2.4 RF không có read-after-write bypass

Slot k+1 không thấy giá trị mà slot k vừa ghi vào RF (do pipeline). Hệ quả:
nếu cần chain qua RF trong cùng 1 PE, cần spacing hoặc đi qua neighbor.

---

## 3. Vocabulary Để Lập Trình Spatial

Mỗi PE có 1 opword 64-bit:

```
[5:0]   op_code      ADD, MAC, PASS0, ...
[9:6]   src0_sel     RF=0, N=1, E=2, S=3, W=4, SPM=5, IMM=6, SPM2=7
[13:10] src1_sel
[17:14] dst_sel      RF destination (mostly RF[0])
[21:18] route_mask   N=8, E=4, S=2, W=1
[63:24] immediate    16 hoặc 32 bit tùy opcode
```

Helper macro [cgra_kernels_cnn.h:40](../07_sw/baremetal/cgra_kernels_cnn.h#L40):
```c
CFGW(op, src0, src1, dst, route, imm)
```

---

## 4. Conv3×3 Spatial Mapping — Tất Cả 16 PE Cùng Compute

### 4.1 Ý tưởng tổng thể

```
4 output pixels song song mỗi CU run:
  PE row r ↔ output pixel y[i+r, j]

Trong mỗi row, 3 PE đảm nhiệm 3 cột kernel:
  PE[r][0] ↔ kernel column 0   (k[0,0], k[1,0], k[2,0])
  PE[r][1] ↔ kernel column 1
  PE[r][2] ↔ kernel column 2
  PE[r][3] ↔ accumulator chain → east FIFO

Sau khi cả 16 PE có partial sum, ta dùng EAST CHAIN
trong cùng row để cộng dồn 3 cột kernel.
```

### 4.2 Layout dữ liệu trong SPM (mỗi PE)

| Vùng | Nội dung | Ghi chú |
|---|---|---|
| `spm[0..2]` | k[0,c], k[1,c], k[2,c] | 3 hệ số kernel cho cột c của PE[r][c] |
| `spm[512..514]` | x[i+r+0, j+c], x[i+r+1, j+c], x[i+r+2, j+c] | 3 pixel cho cùng cột |

→ Cần **dual-port SPM** (port A đọc k, port B đọc x) → tính năng vừa thêm ở
v2 upgrade.

### 4.3 Per-PE config (mỗi PE 1 config khác nhau)

| PE | Slot 0-2 (MAC phase) | Slot 3-7 (reduce phase) |
|---|---|---|
| PE[r][0] | `MAC(SRC_SPM, SRC_SPM2, imm=512, route=E)` | `PASS0(SRC_RF, ROUTE_E)` |
| PE[r][1] | `MAC(SRC_SPM, SRC_SPM2, imm=512, route=0)` | `ADD(SRC_W, SRC_RF, route=E)` |
| PE[r][2] | `MAC(SRC_SPM, SRC_SPM2, imm=512, route=0)` | `ADD(SRC_W, SRC_RF, route=E)` |
| PE[r][3] | `NOP`                                       | `PASS0(SRC_W, ROUTE_E)` |

(Slot 8..15 = NOP để CU finish gọn.)

### 4.4 Per-cycle data flow

```mermaid
flowchart TB
    subgraph T0["Slot 0-2: 3 MAC songsong<br/>(các cột 0,1,2 cùng accumulate độc lập)"]
        direction LR
        A1["PE[r][0]<br/>RF[0] = Σ k[*,0]·x[*,0]"]
        A2["PE[r][1]<br/>RF[0] = Σ k[*,1]·x[*,1]"]
        A3["PE[r][2]<br/>RF[0] = Σ k[*,2]·x[*,2]"]
        A4["PE[r][3]<br/>NOP"]
    end
    T0 -.->|chuyển sang phase reduce| T1

    subgraph T1["Slot 3-7: East-chain reduce"]
        direction LR
        B1["PE[r][0]<br/>PASS0 RF→E"] -->|"east"| B2["PE[r][1]<br/>ADD(W, RF)→E"]
        B2 -->|"east"| B3["PE[r][2]<br/>ADD(W, RF)→E"]
        B3 -->|"east"| B4["PE[r][3]<br/>PASS0 W→E"]
        B4 -->|"east edge"| FIFO["Result FIFO<br/>row r"]
    end
```

### 4.5 Cycle-accurate timeline (cho 1 row, có tính pipeline 3 stages)

```
slot:            0     1     2     3     4     5     6     7     8
─────────────────────────────────────────────────────────────────────
context_pc       0     1     2     3     4     5     6     7     8

PE[r][0]:
  decode/issue  MAC1  MAC2  MAC3  PASS  NOP   ...
  _r           (idle) MAC1  MAC2  MAC3  PASS  NOP
  _r2          (idle)(idle) MAC1  MAC2  MAC3  PASS  NOP
  alu_result    -     -     -     M1    M1+M2 M1+M2+M3 RF[0]
                                              ↑ here partial_0 ready
                                              ↑ broadcast east (data on bus)

PE[r][1]:
  decode/issue  MAC1  MAC2  MAC3  ADD   NOP
  _r           ...
  alu_result    -     -     -     M1    M1+M2 M1+M2+M3 ADD_result
                                              partial_1     partial_0 + partial_1
  data_in_w     ?     ?     ?     ?     M1    M1+M2 partial_0  ...
                (PE[r][0] alu_result lags 2 cycles after issue)

PE[r][2]:
  …tương tự, +2 slots phụ thuộc PE[r][1]…

→ Tổng số slot cần: ~ 3 MAC + 5 reduce ≈ 8 slots
→ Output finalized: ~ slot 10 (do 2-cycle pipeline)
```

**Điểm quan trọng:** "Issue" ở slot k chỉ tạo ra `alu_result` ở slot k+2.
Khi thiết kế DFG, mỗi "hop" dọc east cần ≥ 2 slot khoảng cách.

→ Đó là lý do warmup_skip = 12 trong result FIFO — bằng số slot cần cho data
luồn qua hết pipeline + chain.

### 4.6 Pre-load activations

Đối với output pixel (i, j), pre-load x patch vào tất cả 16 PE thông qua
prefix `0x5xxxxxxx` (SPM broadcast). Mỗi PE nhận cùng 3 pixel — nhưng "cùng"
nghĩa là cùng giá trị tại spm[512..514], không phải cùng patch:

Hmm, broadcast ghi cùng word vào TẤT CẢ 16 PE → KHÔNG phù hợp cho conv vì
mỗi PE[r][c] cần x[i+r, j+c] khác nhau.

**Giải pháp:** dùng per-PE DMA (prefix `0x4xxxxxxx`) — 16 DMA nhỏ, mỗi PE
nhận 3 pixel riêng. Hoặc, **chỉ broadcast theo kernel column**: load cùng
`x[*, j+c]` vào PE[*][c] (4 PE trong cột) — nhưng phần cứng không có "column
broadcast" mode (chỉ all-16 broadcast hoặc per-PE).

→ Phải dùng 16 DMA per-PE riêng (mỗi DMA load 3 pixel). Có thể gộp thành 1
SG-DMA chain 16 descs (mỗi desc 12 byte).

---

## 5. Simpler Demo: 3-Tap FIR (1 row, 3 PE)

Để thử trước khi làm Conv3×3, làm 3-tap FIR filter:

```
y[n] = h0·x[n] + h1·x[n-1] + h2·x[n-2]
```

Mapping:
- PE[0][0]: SPM[0] = h0, đọc x[n] từ tile (west edge), MUL → route east
- PE[0][1]: SPM[0] = h1, đọc x[n-1] từ tile, MUL → ADD với east input, route east
- PE[0][2]: SPM[0] = h2, đọc x[n-2] từ tile, MUL → ADD với east input, route east
- PE[0][3]: PASS0(SRC_W, E) → east edge → FIFO

**Pre-load tile memory với x[*] stream**, dùng tile_auto_inc để cuốn qua n.

Đây là test **đầu tiên** nên làm để chứng minh spatial DFG hoạt động trên
hardware này.

---

## 6. Plan Triển Khai (Chỉ Firmware)

### Phase A — Library framework (1 file mới)

Tạo `07_sw/baremetal/cgra_dfg.h` với:

```c
/* Per-PE config writer (no broadcast — write to slot 0 only of one PE) */
int cgra_pe_set_opword(uint32_t staging_ddr, uint32_t pe_id,
                       uint32_t slot, uint64_t opword);

/* Bulk per-PE config (16 PEs, 16 slots) */
typedef struct {
    uint64_t opword[16];     /* per-slot opword for this PE */
} cgra_pe_program_t;

int cgra_array_program(const cgra_pe_program_t pe_progs[16]);
```

Đây sẽ là replacement cho `cnn_fc_build_col0_chain` — generic hơn.

### Phase B — 3-tap FIR demo (proof of concept)

`07_sw/baremetal/demo_fir_dfg.c` — chứng minh spatial DFG hoạt động:
- Load h0/h1/h2 vào SPM của PE[0][0..2]
- Load stream x[0..N] vào tile bank 0
- Configure 4 PE trong row 0 theo bảng trên
- Run CU với N + 5 cycles
- Đọc output từ RESULT_ROW0

### Phase C — Conv3×3 spatial (4-pixel parallel)

`07_sw/baremetal/cgra_kernels_conv_v2.h`:
- `cnn_conv3x3_spatial_setup()` — program 16 PE configs
- `cnn_conv3x3_spatial_run(input_ddr, output_ddr, j)` — 1 CU run = 4 output pixels
- Outer loop sweep qua j → cover toàn ảnh

### Phase D — DFG compiler (xa hơn)

Tool Python để map một DFG bất kỳ (graph) lên array:
- Input: DFG JSON (nodes = ops, edges = data deps)
- Output: 16 opwords × 16 slots = 16×16=256 instruction
- Verify: tự sinh testbench để kiểm bit-exact với golden

---

## 7. So Sánh: SIMD vs Spatial vs Spatial+Tile

| Pattern | Tận dụng | Use case lý tưởng |
|---|---|---|
| **SIMD** (FC v1, 4 PE active) | 25% | Hardware bị giới hạn — đã pass |
| **Parallel SIMD** (FC v2, 16 PE indep) | 100% MAC | FC, GEMM, pointwise ops |
| **Spatial DFG** (Conv3×3 đề xuất) | 100% MAC + routing | Conv, FIR, stencil, reduction tree |
| **Spatial + Tile** | 100% MAC + tile shift | Large conv (stream image) |

Mục tiêu cuối cùng = **Spatial + Tile**: image streaming qua tile memory,
DFG ổn định, kết quả ra liên tục mỗi cycle. Đây là kiến trúc CGRA "đúng
nghĩa" và là lý do CGRA tồn tại.

---

## 8. Tóm Tắt — Cần Làm Gì Tiếp

| Mục | Cần thay đổi? | Mức độ |
|---|---|---|
| RTL | **KHÔNG** — đã đủ sau v2 fix | — |
| Firmware: per-PE program API | ✓ Mới | Dễ (~50 LOC) |
| Firmware: FIR demo | ✓ Mới | Trung bình (~150 LOC + timing tune) |
| Firmware: Conv3×3 spatial | ✓ Mới | Khó (~400 LOC + per-pixel DMA) |
| Tooling: DFG compiler | ✓ Mới (option) | Khó (~1000 LOC Python) |

**Đề xuất bước đầu:** làm Phase A + B (per-PE API + FIR demo) trước. Đây là
proof-of-concept để chứng minh kiến trúc spatial hoạt động trên silicon
hiện tại. Conv3×3 spatial sẽ dễ hơn nhiều khi đã có FIR demo chạy được.

---

## 9. File References

| File | Vai trò trong spatial design |
|---|---|
| [cgra_pe.sv](../00_src/cgra_pe.sv) | Per-PE operand mux (SRC_N/E/S/W), route_mask, 3-stage pipeline |
| [cgra_tile.sv](../00_src/cgra_tile.sv) | Broadcast pe_result ra cả 4 hướng |
| [cgra_array.sv](../00_src/cgra_array.sv) | Mesh wiring (PE[y][x] → PE[y][x+1] qua east-west) |
| [cgra_config_broadcaster.sv](../00_src/cgra_config_broadcaster.sv) | Slot-0 broadcast — **TẮT** cho spatial (cần per-slot configs) |
| [cgra_kernels_cnn.h](../07_sw/baremetal/cgra_kernels_cnn.h) | Tham khảo `cgra_config_pe_slot()` để viết per-PE per-slot |
| [tb_suite_cnn_kernel.svh](../01_bench/include/tb_suite_cnn_kernel.svh) | Tests CK14, CK23-25: spatial chain readout patterns đã được verify |
