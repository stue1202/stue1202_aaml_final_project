# Final Project: BERT-Medium Accelerator

## Additional Comment

### Results (65 MHz, all 5 public test cases PASS)
| | time |
|---|---|
| one inference | 0.990 s |
| 5 test cases | 4.951 s |

Resources: 158 DSP48E1, 49,376 slice LUTs; timing met (WNS +0.023 ns).

Baseline (software only): ~52.6 G cycles / 810 s per inference.

### Hardware (`Platform/hw/srcs/`)
- `NPU.v` - top level: CUSTOM-0 command decoder, AXI read/write engines,
  128-PE matrix-multiply array (FullyConnected and BatchMatMul), and the
  elementwise unit. The AXI interface ports are unchanged.
- `fc_pe.v` - processing element (one token row per PE). Two weight columns are
  packed as `w1 * 2^16 + w0`, so one DSP48 does two int8 MACs per cycle;
  ping-pong column buffers feed the array when `K % 4 == 0`.
- `fc_requant.v` - bit-exact TFLM requantisation (MultiplyByQuantizedMultiplier).
- `ew_unit.v` - int8 ADD / SUB / MUL / SQUARED_DIFFERENCE, last-axis sums (MEAN),
  softmax and the BatchMatMul operand transpose.
- `cp_unit.v` - strided word-copy DMA for RESHAPE / TRANSPOSE.

### Software
- `Platform/sw/app/npu_fc.h`, `npu_fc.cc` - NPU driver (custom instructions,
  cache maintenance with cbo.clean / cbo.flush / fence.i).
- TFLM changes are all in `Platform/sw/tflm_patches/`:
  - `kernels/internal/reference/integer_ops/fully_connected.h` - the int8
    FullyConnected used by this model lives here (not in
    `reference/fully_connected.h`), so the NPU call is placed in this file.
  - `micro/kernels/batch_matmul.cc` - BatchMatMul on the NPU (one launch per head).
  - `integer_ops/add.h`, `integer_ops/mul.h`, `reference/sub.h`,
    `reference/reduce.h`, `micro/kernels/squared_difference.cc` - elementwise ops
    and MEAN on the NPU; `aaml_npu_ew.h` maps tensor shapes onto the unit.
  - `reference/transpose.h`, `micro/kernels/reshape.cc` - TRANSPOSE / RESHAPE
    copies on the DMA (`reference/aaml_copy.h`).
  - `reference/softmax.h`, `integer_ops/aaml_lut_broadcast.h` - bit-exact
    lookup-table softmax / broadcast fallbacks.
- `Platform/sw/runtime/linker.ld` - **platform bug fix**: `.sbss` / `.sdata`
  were not listed, so small globals and static locals were placed after
  `__bss_end` and were never zeroed by `crt0` (they kept values left in DDR by
  the previous program). They are now part of `.bss` / `.data`.
- No custom memory layout; the original `bert_medium_int8.tflite` is used.

### Build settings
`Platform/sw/project.mk` (git-ignored) used for the numbers above:
```
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0
```

### Verification
- `Platform/hw/sim/run_tests.sh` - Verilator regression (38 cases, random AXI
  timing, bit-exact against a Python model of the TFLM kernels).
- `Platform/sw/host_tests/run.sh` - host tests of the kernel patches.
- `Platform/sw/tools/board_run.py` - non-interactive board runner.
