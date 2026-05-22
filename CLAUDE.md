# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

4x4 CGRA (Coarse-Grained Reconfigurable Array) accelerator IP for Sparse Spiking Neural Networks (SNN), License Plate Recognition (LPR) inference, and MNIST CNN inference. Targets Xilinx Zynq-7000 (XC7Z020) at 50 MHz with PetaLinux 2022.2 deployment. All RTL is SystemVerilog. Simulation uses Cadence Xcelium 20.09. Current bitstream: `bitstreams/cgra_top.bit` (SPM_DEPTH=1024, silicon-validated on Haoyue board).

## Build & Simulation Commands

```bash
make sim                # Full simulation flow (compile + elaborate + run, ~9152 tests incl. v2 suite)
make compile            # xmvlog compilation only
make build              # xmelab elaboration only
make run                # xmsim simulation only
make gui                # Interactive SimVision waveform debugging
make lint               # Xcelium lint checks
make hal                # Genus RTL synthesizability check (check_design -unresolved)
make vivado_lint        # Vivado RTL elaboration lint (synth_design -rtl)
make lint_static        # All three static lint flows in sequence
make lint_all           # lint_static + X-propagation simulation
SEED=12345 make sim     # Run with custom random seed
make cov                # Simulate with coverage collection (COV=1)
make cov_report         # Generate text coverage summary
make cov_gui            # Open SimVision with coverage database
make syn                # Genus synthesis (scripts/genus_syn.tcl)
make lec                # Conformal LEC (scripts/conformal_lec.tcl)
make full               # Complete flow: sim + syn + lec
make clean              # Remove simulation/synthesis artifacts
```

FPGA Deployment (Xilinx XSDB / Zynq-7000):
```bash
make program BIT=bitstreams/cgra_top.bit      # Program PL + init PS (current bitstream)
make program BIT=... PS_INIT=0                # Program PL only (no PS init)
make fpga_status                              # Read FPGA state + CGRA registers
make run_elf ELF=07_sw/build/app BIT=...      # Load & run bare-metal ELF on ARM
make reg_dump                                 # Dump all 30 CGRA APB registers
make reg_read REG=DMA_STATUS                  # Read single register
make reg_write REG=DMA_SRC VAL=0x10000000     # Write register
make hw_server_start                          # Start Xilinx hw_server daemon
make hw_server_stop                           # Stop hw_server
HW_HOST=192.168.1.100 make program BIT=...    # Use remote hw_server (Windows)
make pull_bit                                 # Pull bitstream from Vivado project
make pull_all                                 # Pull bitstream + ps7_init + hwh
make deploy                                   # Pull bitstream + program FPGA (one command)
make vivado_reports                           # Show timing/utilization/DRC reports
```

Vivado project path (Windows via WSL2): `/mnt/c/Users/thanh/Desktop/FPGA_CGRA/` (override with `VIVADO_PROJECT=`).

Software (07_sw/):
```bash
cd 07_sw && make all                              # Native build
cd 07_sw && make CROSS=arm-linux-gnueabihf- all   # ARM cross-compile for Zynq
cd 07_sw && make test                             # Golden model tests
cd 07_sw && make dump_hex                         # Generate .mem files for Suite RAP
```

Bare-metal hardware regression (07_sw/baremetal/):
```bash
make baremetal           # Build cgra_test.elf with arm-none-eabi-gcc
make run_baremetal       # Program FPGA + load ELF + capture UART (CH340 @ 115200)
make demo                # Build demo_ascii.elf — ASCII Image Accelerator demo
make run_demo            # Program FPGA + load demo + capture UART
make bench               # Build bench_cgra.elf — 11-category performance benchmark
make bench_res           # Build bench_resolution.elf — resolution sweep for demo planning
make bench_tai           # Build bench_tile_autoinc.elf — tile auto-inc deep verification + benchmark
make demo_lpr            # Build demo_lpr.elf — VN plate OCR ARM-only golden inference
make demo_lpr_cgra       # Build demo_lpr_cgra.elf — LPR v1 with CGRA FC (INT16 tiled)
make demo_lpr_cgra_v2    # Build demo_lpr_cgra_v2.elf — LPR v2 with DMA→SPM + SPM_AUTO_INC
make demo_lpr_cgra_v2_smoke  # Build demo_lpr_cgra_v2_smoke.elf — first-image smoke test
make mnist_sweep         # Build demo_mnist_sweep.elf — full MNIST accuracy sweep
make mnist_per_stage     # Build demo_mnist_per_stage.elf — per-stage cycle accounting (Ch5 Table 5.6)
make mnist_hdmi          # Build demo_mnist_hdmi_bm.elf — locked head-to-head HDMI demo
make mnist_cgra_v2       # Build demo_mnist_cgra_v2.elf — v2 16-PE FC vs v1 4-PE FC timing comparison
make bench_compare       # Build bench_compare.elf — ARM vs CGRA cycle comparison
```
The demo (`07_sw/baremetal/demo_ascii_inverter.c`) is a Vitis-BSP-style
standalone application that inverts an 8x8 letter Z through the CGRA
end-to-end (DMA + CU + GIC IRQ). It uses real XScuGic / Xil_DCache* /
Xil_Exception* APIs from the Vitis BSP source tree at
/tools/Xilinx/2025.1/data/embeddedsw/, with hand-rolled stand-ins for
xparameters.h, bspconfig.h, and xscugic_g.c (these would be auto-
generated by Vitis Workbench on Windows). The .c source itself is
identical between both build paths — designed to drop into a Vitis
Workbench Empty Application project for live demos with zero edits.

25 test groups (96 checks) split into three rounds. Round 1 covers the APB
CSR file, 1D/2D DMA (varied sizes, back-to-back, tile bank isolation), all
four RESULT_ROW registers + RESULT_DATA, PASS0 East/South routing, loop
control, CU_CYCLES monotonicity, IRQ_STATUS W1C, 20-iteration stress, and
CU soft reset. Round 2 adds the ALU smoke test (ADD/SUB/MUL/AND/OR/XOR),
multi-instruction context programs via cgra_config_pe_slot, nested LOOP2
over LOOP, North + West routing + 3-way multicast, MAC saturation to the
40-bit accumulator boundary, DMA + CU concurrency, and DMA error / register
protection. Round 3 adds end-to-end GIC interrupt delivery: a bare-metal
ARMv7 GIC v1 driver in gic.{h,c} sets up the distributor + CPU interface,
the IRQ vector in start.s saves context and dispatches via gic_irq_entry,
and test 25 verifies DMA-done + CU-done IRQ delivery, masked-path silence,
and 5 back-to-back deliveries. The CGRA `irq` net is also wired to LED4
on the board and the LED has been visually confirmed to pulse during the
test (rapid burst during the CU sub-test, then 5 distinct pulses for the
back-to-back DMAs). Code links to OCM (0x4000), DMA staging in DDR
(0x100000). UART monitor lives in `scripts/uart_monitor.py` and writes
to `02_log/uart.log`.

The current bitstream also includes a Vivado System ILA monitoring the
CGRA AXI master, the APB control interface, and the DMA debug signals
(`dbg_dma_busy`, `dbg_dma_read_state[2:0]`, `dbg_dma_write_state[2:0]`,
`dbg_dma_fifo_full`, `dbg_dma_fifo_empty`, `dbg_dma_write_words_remaining`,
plus the `irq` output). Open the Vivado hardware manager and refresh
device to capture traces if any future test fails.

## Directory Layout

- **00_src/** — RTL sources (SystemVerilog). Core modules: cgra_top, cgra_pe, cgra_array (parameterized N*M), cgra_dma_engine, cgra_control_unit, cgra_apb_csr, cgra_tile_memory, cgra_tile. Routing logic is inline in cgra_pe.sv (route_mask). Uses BSG memory library (bsg_mem/).
- **01_bench/** — Testbench. tb_top.sv is the top-level. `include/` has layered components: tb_defs.svh (macros, address map, opcodes), tb_tasks.svh (APB/AXI/DMA driver tasks + clocking-block variants), tb_scenario_gen.svh (constrained-random classes + generators), tb_coverage.svh (4 covergroups + manual counters), tb_protocol_checkers.svh (AXI4/APB monitors), and 20+ test suite files (tb_suite_*.svh, tb_isa_regression.svh, tb_test_suites.svh).
- **02_log/** — Simulation logs (compile.log, elaborate.log, sim.log)
- **03_sim/** — Xcelium working directory (generated)
- **04_syn/** — Synthesis outputs (Genus)
- **05_lec/** — Logical equivalence check outputs (Conformal)
- **06_doc/** — Thesis documentation (LaTeX)
- **07_sw/** — C software: driver/ (UIO+CMA+devmem Linux driver), lib/ (cgra_tiler for im2col/convolution tiling, lpr_golden model, cgra_baremetal_shim), app/ (lpr_golden_test, test_tiler, dump_cgra_hex — host-side helpers)
- **07_sw/baremetal/** — Bare-metal hardware regression for the CGRA. arm-none-eabi-gcc built ELF that runs from OCM, configures UART0, and exercises the CGRA over the AXI GP0 APB interface. Files: start.s (vectors + VBAR + VFP enable + IRQ-mode SP + BSS + IRQ vector saving caller-saved regs and dispatching via gic_irq_entry), linker.ld (OCM 0x4000 + vectors + IRQ stack at 0x1EFC0 + SVC stack at 0x1FFC0 + DDR scratch at 0x100000), cgra.h (full ISA opcodes incl. `SRC_SPM2=7` and `CGRA_PFX_SPM_BCAST=0x5xxxxxxx` for v2, 1D/2D DMA + async helpers, single-slot and multi-slot PE config double-pump, cgra_wait_dma_and_cu for concurrency tests), gic.h / gic.c (bare-metal ARMv7 GIC v1 driver targeting Zynq distributor 0xF8F01000 + CPU interface 0xF8F00100, ~150 LOC, no Vitis BSP — gic_init / gic_register_isr / gic_enable_irq_id and a gic_irq_dispatch top-half for the IRQ vector), uart.h (Zynq UART0 driver, baud divisors matching ps7_init, per-line drain), main.c (25-group / 96-check regression covering registers, DMA, ALU, MAC, multi-context, all 4 routing directions, multicast, concurrency, error path, and end-to-end GIC interrupt delivery), **cgra_kernels_cnn_v2.h** (v2 FC kernel: 16 neurons/group, dual-port SPM MAC, 4-column east-chain readout with NOP drain step), **demo_mnist_cgra_v2.c** (v1 vs v2 timing + accuracy comparison demo).
- **scripts/** — TCL scripts for synthesis, LEC, and FPGA deployment (xsdb_program.tcl, xsdb_status.tcl, xsdb_run_elf.tcl, xsdb_regmap.tcl, xsdb_debug_uart.tcl). Requires ps7_init.tcl exported from Vivado block design for PS initialization. uart_monitor.py is a pyserial reader for the CH340 UART (/dev/ttyUSB2 in WSL2).
- **07_sw/cnn_eval/** — Python training + quantization pipeline for MNIST CNN demo (train_mnist.py, quantize_cgra.py, emit_smoke_fixture.py, emit_sweep_fixture.py, golden_sim.py). Generates `mnist_weights_spm.bin` (weight blob for DMA→SPM), `mnist_smoke_fixture.h`, and `mnist_sweep_fixture.h`.
- **07_sw/linux/** — PetaLinux userspace tools (lpr_eval.c, lpr_live_demo_v2.c, lpr_hdmi_demo.c, lpr_fc_probe.c, fclk2_enable.c, run_demo_{arm,cgra}.sh)
- **bitstreams/** — Staging directory for .bit files generated from Windows Vivado (current: cgra_top.bit)

## Architecture

```
Host CPU (APB) -> APB CSR (30 regs) -> Control Unit (IDLE->RUN->FINISH FSM, nested loops, timeout)
                                     -> DMA Engine (AXI4 master, 32-word FIFO, 2D strided) <-> AXI RAM
                                     -> Tile Memory (4 banks * 4096 * 32b, double-buffered)
                                     -> 4x4 PE Array (parameterized mesh, broadcast routing)
```

Each PE contains: Config RAM (16x64b multi-context BSG SRAM), Register File (16x32b), Scratchpad (256x32b SRAM), ALU/MAC (40-bit saturating accumulator, 3-stage pipeline: decode→_r→_r2), 5-port Router (N/E/S/W/Local, unicast/multicast).

**ISA (21 ops):** ADD, SUB, MUL, MAC, AND, OR, XOR, SHL, SHR, CMP_GT, CMP_LT, CMP_EQ, LOAD_SPM, STORE_SPM, ACC_CLR, PASS0, PASS1, NOP, LIF (neuromorphic), RELU, MAX.

**Operand source selectors (4-bit):** SRC_RF=0, SRC_N=1, SRC_E=2, SRC_S=3, SRC_W=4, SRC_SPM=5 (Port A — activation, auto-inc base=0), SRC_IMM=6, **SRC_SPM2=7 (v2 — Port B, auto-inc base=immediate, weight access)**.

**Extensions:** Mixed-precision INT8x4 / INT16x2 SIMD (config bits [50:49]), dynamic branching from PE predicate to CU PC (config bits [48:44]), nested hardware loops (2 levels), **dual-port SPM (v2) — Port A activation + Port B weight enables true 16-PE parallel MAC**.

**Key parameters:** DATA_WIDTH=32, CONFIG_WIDTH=64, CONTEXT_DEPTH=16, NUM_PES=16 (4x4), FIFO_DEPTH=32, BANK_DEPTH=4096, SPM_DEPTH=1024 (per PE, 4 KB scratchpad).

**v2 RTL Upgrade — Dual-Port SPM + All-16-PE Parallel MAC (verified by Suite V2U):**
- `cgra_pe.sv:190–193` — Added Port B read path `spm_rdata2`/`spm_addr2`. Both ports share `spm_mem` BRAM (Vivado infers RAMB36 TDP mode).
- `cgra_pe.sv:241` — `src1_sel == 4'd7` (`SRC_SPM2`) routes Port B to operand1.
- `cgra_pe.sv:636–645` — Port A `spm_addr = spm_iter_cnt + context_pc` (base=0). Port B `spm_addr2 = immediate + spm_iter_cnt + context_pc` (immediate encodes weight base, e.g., 512).
- `cgra_dma_engine.sv:472` — DMA prefix `0x5xxxxxxx` routes as `DST_SPM` (alongside `0x4xxxxxxx`).
- `cgra_top.sv:307` — `dma_spm_bcast_en` asserts all 16 `dma_spm_we[i]` simultaneously when prefix bits[31:28] == `4'h5`.
- Backward-compat: v1 firmware uses `OP_MAC(SRC_W, SRC_SPM, imm=0)` → `spm_addr = 0+iter+pc` (unchanged behavior). All 9,148 v1 tests still pass.
- Production firmware: [`07_sw/baremetal/cgra_kernels_cnn_v2.h`](07_sw/baremetal/cgra_kernels_cnn_v2.h) implements FC v2 (16 neurons/group, 4× fewer CU runs).

**Hardware quirks discovered during bring-up** (relevant when writing PE programs):
- The CU **always runs PC 0..15 to completion**. `LOOP_END` only confines the PC while `LOOP_COUNT > 0`; once the loop exhausts, PC advances naturally through to slot 15 before `done` asserts. Tests must keep slots `LOOP_END+1..15` NOP-clean (NOP doesn't write `alu_result`) or the last PC's value will overwrite the loop body's result.
- The 3-stage PE pipeline (decode → _r → _r2) **has no RF read-after-write bypass**. A dependent RF read in slot N+1 sees stale data because slot N's writeback hasn't landed yet. Multi-instruction RF chaining within one PE needs spacing or routing through neighbor ports.
- `src0_sel`/`src1_sel` is both a source-type selector AND the RF read address; effectively only `RF[0]` is readable (`SRC_RF=0` reads `RF[rf_raddr=0]`; values 1-6 select N/E/S/W/SPM/IMM, not RF[1..6]). `dst_sel` is a real 4-bit RF write address, but writes to `RF[1..15]` are functionally invisible.
- The MAC accumulator update has the **same pipeline hazard** — only ~1/3 of back-to-back MACs contribute. Use enough cycles (the saturation test runs 512 to peg MAX_POS_40 = 0x7F_FFFF_FFFF, with 32-bit output clamped to 0x7FFFFFFF).
- `IRQ_STATUS[2]` is W1C and clears immediately. The latched `DMA_ERROR` register is sticky until the next `DMA_CTRL[0]` start, not on IRQ W1C.
- **SPM auto-inc slot boundary asymmetry**: In a multi-pass MAC loop (LOOP_COUNT>1), the SPM and tile address pairing at loop wrap boundaries is not symmetric. Empirically: single-pass reads SPM addrs {2..13} (12 slots out of 16); 2-pass pass-0 reads 15 SPM addrs vs 14 tile addrs; 2-pass pass-1 reads 11 SPM addrs vs 12 tile addrs. The SPM addr formula is `imm + spm_iter_cnt + context_pc`. This causes per-neuron MAC deltas between hardware and pure-analytic golden models — check `06_doc/demo_audit.md` and `tb_suite_cnn_kernel.svh` for the bitmask probe methodology. Use argmax correctness (not per-accumulator exact match) as the smoke pass criterion.
- **v2 16-PE MAC slot count differs from 1-PE**: With all 16 PEs running MAC simultaneously, the result FIFO push pressure (4 rows pushing every cycle) causes 1–2 extra global_stall pulses, dropping the MAC commit count from 12 slots {2..13} (1-PE baseline) to 11 slots {2..12} during the MAC CU. **A drain CU step (write NOP to all PE slots + run PC_END=15)** flushes the pipeline residual: the MAC `op_code_r2` residual fires 2 more writebacks during the drain's first 2 cycles, committing slots 13, 14 with the correct values. Total = 13 slots {2..14} = sum 2..14 = 104 per unit weight. **Production FC v2 firmware MUST include the drain CU step** between MAC loop and east-chain readout — otherwise the last 2 MAC contributions (~15% of dot product) are lost. See `tb_suite_v2_unit.svh::V2U_03` for the verified pattern.
- **v2 east-chain readout RF[0] corruption**: A naive `PASS0(SRC_W, dst=0)` on relay PEs writes RF[0]=west_input, destroying the MAC dot product before later rounds can read it. The v2 fix uses `dst=1` for both readout configs (`PASS0(SRC_RF, dst=1, ROUTE_E)` for target column, `PASS0(SRC_W, dst=1, ROUTE_E)` for relays), so PASS0 writes RF[1] while RF[0] is preserved across all 4 readout rounds. `data_out_e = alu_result` is independent of `dst_sel`, so east-chain propagation still works correctly.
- **PE pipeline gating across CU runs**: `global_stall = (state != STATE_RUN)` ([cgra_control_unit.sv:321](00_src/cgra_control_unit.sv#L321)) — PE pipeline registers and writebacks are frozen between CU runs, but pipeline residuals (`op_code_r2`, `mult_ext_r2`, `operand_r2`) carry MAC values into the next CU run unless explicitly drained.

## APB Register Map (30 registers, 0x00-0x80)

DMA: DMA_CTRL(0x00 RW), DMA_STATUS(0x04 RO), DMA_SRC(0x08 RW), DMA_DST(0x0C RW), DMA_SIZE(0x10 RW), DMA_SRC_STRIDE(0x14 RW), DMA_ROWS(0x18 RW), DMA_COLS(0x1C RW).
CU: CU_CTRL(0x20 RW), CU_STATUS(0x24 RO), CU_CYCLES(0x28 RO), CU_TIMEOUT(0x2C RW).
IRQ: IRQ_STATUS(0x30 W1C — [0] DMA Done, [1] CU Done, [2] DMA Error), IRQ_MASK(0x34 RW).
Error/PC: DMA_ERROR(0x38 RO), CU_PC_END(0x3C RW — [3:0] last PC slot before array_done, default 15).
Result: RESULT_DATA(0x40 RO), RESULT_STATUS(0x44 RO).
Loop L1: LOOP_START(0x48 RW), LOOP_END(0x4C RW), LOOP_COUNT(0x50 RW).
Result FIFO: RESULT_SKIP(0x54 RW — [7:0] warmup skip count, default 12).
Row Results: RESULT_ROW0-3(0x58-0x64 RO).
Loop L2: LOOP2_START(0x68 RW), LOOP2_END(0x6C RW), LOOP2_COUNT(0x70 RW).
Double-Buffer: TILE_BANK_SEL(0x74 RW).
Tile Auto-Inc: TILE_AUTO_INC(0x78 RW — [0] enable tile addr auto-advance by 16/loop iter).
SG-DMA: DMA_DESC_HEAD(0x7C RW), DMA_DESC_STATUS(0x80 RO).

Error: DMA_ERROR(0x38 RO) — [0] error_flag, [2:1] error_code (W1C via IRQ_STATUS[2]).

Protected registers: DMA_SRC/DST/SIZE/STRIDE/ROWS/COLS rejected while DMA busy. CU_TIMEOUT/LOOP*/LOOP2*/TILE_AUTO_INC rejected while CU busy. TILE_BANK_SEL rejected while DMA or CU busy. DMA_CTRL[0] and CU_CTRL[0] auto-clear after 1 cycle.

## Testbench Architecture

5-layer modular TB with 27+ test suites, ~9148 tests + UVM-inspired transaction layer:
- Layer 1: tb_defs.svh — macros, constants, assertion helpers (CHECK_EQ, ASSERT_TRUE, etc.)
- Layer 2: tb_scenario_gen.svh — constrained-random classes (cgra_dma_stim, cgra_pe_stim, cgra_apb_stim) + sequence base classes
- Layer 3: tb_tasks.svh — APB/DMA/PE driver tasks + clocking-block variants (apb_cb_write/read)
- Layer 4: tb_coverage.svh — 4 covergroups (DMA xfer, PE ISA, CU flow, APB regs) + manual counters
- Layer 5: Protocol checkers + 24 test suites
- Layer 6 (UVM-inspired): tb_transactions.svh, tb_config.svh, tb_drivers.svh, tb_monitors.svh, tb_scoreboard.svh, tb_agents.svh, tb_env.svh — class-based verification infrastructure with APB/AXI monitors, DMA/PE scoreboards (21-opcode golden ALU + SIMD), mailbox-connected agents

Clocking blocks: `apb_cb` (drive #1, sample #1step), `axi_cb` (sample-only). Watchdog: TB_WATCHDOG_NS (100ms default). Error threshold: MAX_ERRORS (50 default). Verbosity: +define+TB_VERBOSE or +VERBOSITY=N plusarg.

**Suite V2U: v2 16-PE upgrade verification** ([tb_suite_v2_unit.svh](01_bench/include/tb_suite_v2_unit.svh)):
- `V2U_01a` — `src1_sel == 4'd7` reads from `spm_rdata2` (Port B). Probe: Port A=1 uniform, Port B=2^k bitmask. Expected `0x3FFC` (= bits 2..13 set, 12 slots × Port B values).
- `V2U_01b` — `spm_addr2 = imm + iter + pc` immediate offset applies. Port A=100, Port B[512+k]=k. Expected sum 100·k for k∈{2..13} = 9000.
- `V2U_02` — DMA prefix `0x5xxxxxxx` writes the same word to all 16 PE SPMs in one transfer. Hierarchical peek of 16 PEs × 16 words = 256 matches.
- `V2U_03` — End-to-end 16-PE parallel MAC + 4-column east-chain readout. Each PE_i computes (PE_id+1) × 104. Includes the drain-CU pipeline-flush step and `PASS0(dst=1)` to preserve RF[0] across readout rounds. Verified ALL 16 PE results match golden via the actual RESULT_ROW0..3 read path (not just hierarchical peek).

## HDMI Pipeline Integration (scripts/build_cgra_hdmi_pynqz2_clean.tcl)

Live HDMI video output integration into the PYNQ-Z2 Vivado block design (separate project at `C:\Users\thanh\Desktop\CGRA_PYNQ\`). Pipeline: `axi_vdma` + `axi_dynclk` + `rgb2dvi` + `v_tc`, sharing PS7 HP0 with CGRA DMA. Current script: `scripts/build_cgra_hdmi_pynqz2_clean.tcl`.

Run sequence in Vivado Tcl console:
```tcl
source C:/Users/thanh/Desktop/CGRA_project/scripts/build_cgra_hdmi_pynqz2_clean.tcl
# then: Reset Output Products → Generate Output Products → Create HDL Wrapper → Generate Bitstream
```

**Critical design rules** (learned from V79→V156 debug session):
- `proc_sys_reset_5x` must NOT exist — `PXL_CLK_5X_O` is a BUFIO that cannot drive fabric. Use `proc_sys_reset_video` with `PXL_CLK_O` (1x pixel clock) for `rgb2dvi_0/aRst`. BD-41-1343 timing warning is safe to ignore.
- HDMI TX ports must be flat individual ports (`hdmi_tx_clk_p`, `hdmi_tx_d_p[0:2]`) matching `constrs_pynq_z2.xdc`. Do NOT use `make_bd_intf_pins_external` on `rgb2dvi/TMDS` — creates `TMDS_0`/`hdmi_out_1` naming that triggers DRC UCIO-1.
- `xlconstant` driving `hdmi_tx_en` must have `CONFIG.CONST_VAL=1` (default is 0, which disables the HDMI transmitter).
- AXI address assignment order: VDMA 0x43000000, DynClk 0x43C10000, VTC 0x43C20000, CGRA 0x43C00000.
- Digilent IP repos: `C:/Users/thanh/Desktop/zynq7020_2022/zynq7020/ip_repo` and `C:/Users/thanh/Desktop/vivado-library/...` (must be in `ip_repo_paths`).

## CNN/MNIST Demo Pipeline (07_sw/cnn_eval/)

Architecture: 28×28 INT8 → Conv3×3×8 → ReLU+MaxPool → Conv3×3×16 → ReLU+MaxPool → FC 400→64 → FC 64→10 → argmax. All features silicon-validated; only SW tasks remain.

```bash
cd 07_sw/cnn_eval
python3 train_mnist.py          # Train + quantize CNN, produces mnist_cgra.pt
python3 quantize_cgra.py        # Export INT16 weight blobs (mnist_weights_spm.bin)
python3 emit_smoke_fixture.py   # Generate mnist_smoke_fixture.h (one-image golden)
python3 emit_sweep_fixture.py   # Generate mnist_sweep_fixture.h (full test sweep)
python3 golden_sim.py           # Run Python golden inference for comparison
```

Open demo tasks (from 06_doc/demo_audit.md):
- **D4**: `demo_mnist_sweep.elf` — full accuracy + FPS measurement, ARM baseline comparison
- **D5**: Kyber-512 Barrett reduction kernel (`cgra_kernels_kyber.h`) + golden reference + demo ELF
- **D6**: Update thesis title + abstract

## v2 Documentation References (06_doc/)

- `fc_layer_workflow_detailed.md` — Complete end-to-end trace of v1 FC1 execution with Mermaid sequence diagrams (15 sections, 6 phases, signal-level reference table).
- `cgra_spatial_dataflow_design.md` — Design doc for spatial DFG mapping (Conv3×3 all-16-PE example). Confirms RTL supports per-PE config + N/E/S/W routing for true spatial CGRA.
- `v2_verification_plan.md` — 3-layer verification strategy (Unit/Integration/E2E) for v2 RTL changes.

## v2 RTL Files Modified

- `00_src/cgra_pe.sv` — Added `spm_addr2`, `spm_rdata2` (Port B), `SRC_SPM2=7` operand mux. Modified `spm_addr` formula (Port A base=0, no immediate). Backward compat for v1 (which uses imm=0).
- `00_src/cgra_dma_engine.sv:472` — Extended `dst_kind` decode: prefix `0x5xxxxxxx` now routes as `DST_SPM` alongside `0x4xxxxxxx`.
- `00_src/cgra_top.sv:306–321` — Replaced 16 individual `dma_spm_we[i]` assigns with broadcast-aware logic: `dma_spm_bcast_en = (addr[31:28] == 4'h5)` ORs into all 16 enables.

## Makefile Variables

- `SEED` — Random seed for simulation (default: auto-generated)
- `TEST_ITERS` — Number of test iterations
- `CYCLES` — Simulation cycle limit
- `CORE` — Parallel compilation jobs
- `COV` — Enable coverage (COV=1)
- `COV_TEST` — Coverage test name (default: full_sim)
