# Final Project: BERT-Medium Accelerator

## Additional Comment

### Results (70 MHz, all 5 public test cases PASS)
| | time |
|---|---|
| one inference | 0.168 s (11.78 M cycles) |
| 5 test cases | 0.841 s |

Resources: 184 DSP48E1, 49,723 slice LUTs, 101.5 BRAM tiles; timing met
(WNS +0.075 ns).

Baseline (software only): ~52.6 G cycles / 810 s per inference.

### Custom memory layout
**This project uses a custom memory layout.** The original
`bert_medium_int8.tflite` is used unmodified, but inside a fused attention
block Q / K / V, the scores and the softmax output are kept in static scratch
buffers (`sw/project/aaml_fuse.cc`) in head-major, 128-byte-row format instead
of the TFLM arena layout, and the intermediate tensors of fused operators are
not materialised.

### Hardware (`Platform/hw/srcs/`)
The AXI interface ports are unchanged.
- `NPU.v` - top level: CUSTOM-0 command decoder, AXI port sharing.
- `mm_array.v`, `fc_pe.v` - 128-PE 1-D systolic matrix-multiply array
  (FullyConnected and BatchMatMul). Each PE has one DSP48 running at 2 x clk
  (`clk2x.v`) on two packed weight columns = 4 int8 MACs per clock, so the array
  consumes one 32-bit weight word per clock, the full AXI read bandwidth. Two
  drain chains and two requantisers; outputs can be written strided or
  transposed, which removes the RESHAPE / TRANSPOSE operators.
- `fc_requant.v`, `mbqm.v` - bit-exact TFLM MultiplyByQuantizedMultiplier.
- `ln_unit.v` - residual ADD + LayerNorm (11 TFLite operators) in one pass.
- `sm_unit.v` - attention score scaling, mask and softmax.
- `cp_unit.v` - strided word-copy DMA (embedding GATHER).

### Software
- `Platform/sw/project/aaml_fuse.cc` - operator fusion. All kernels are
  registered through a wrapper; at start-up the graph is pattern-matched into
  17 LayerNorm and 8 self-attention macros. Every macro is bit-exact with the
  reference kernels, and anything that does not match runs its normal kernel.
- `Platform/sw/app/npu_fc.h`, `npu_fc.cc` - NPU driver (custom instructions,
  cache maintenance with cbo.clean / cbo.flush / fence.i).
- TFLM changes are all in `Platform/sw/tflm_patches/`:
  - `reference/batch_matmul.h`, `reference/integer_ops/fully_connected.h` - NPU
    calls for operators outside a fused block. The int8 FullyConnected of this
    model is the one in `integer_ops/`; `reference/fully_connected.h` only has
    the float / uint8 versions and is never executed.
  - `micro/kernels/batch_matmul.cc` - faster operand transpose.
  - `micro/micro_mutable_op_resolver.h` - `AddWrapped()` for the wrappers.
  - the other files are faster bit-exact CPU fallbacks (lookup tables, block
    copies).
- `Platform/sw/runtime/linker.ld` - **platform bug fix**: `.sbss` / `.sdata`
  were not listed, so small globals and static locals were placed after
  `__bss_end` and were never zeroed by `crt0` (they kept values left in DDR by
  the previous program). They are now part of `.bss` / `.data`.

### Build settings
`Platform/sw/project.mk` (included in this repository) selects the model:
```
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0
```

### Verification
- `Platform/hw/sim/cosim/run.sh` - whole-model co-simulation: an x86 build of the
  stock TFLM kernels against the firmware kernels driving the Verilated
  `NPU.v`; every materialised operator output is compared (5 public cases and
  random inputs with random sequence lengths, random AXI timing).
  `NOFUSE=1` checks the NPU calls inside the kernels instead of the macros.
- `Platform/hw/sim/run_tests.sh` - Verilator unit regression of the
  matrix-multiply array and the copy unit (34 cases, random AXI timing).
- `Platform/sw/host_tests/run.sh` - host tests of the kernel patches.
- `Platform/sw/tools/board_run.py` - non-interactive board runner.
