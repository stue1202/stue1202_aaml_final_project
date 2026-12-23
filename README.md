# Final Project: BERT-Medium Accelerator

## Additional Comment

### Results (70 MHz, all 5 public test cases PASS)
| | time |
|---|---|
| one inference (mean) | 0.1564 s (10.95 M cycles) |
| one inference (slowest) | 0.1657 s (11.60 M cycles) |
| 5 test cases | 0.782 s |

The time depends slightly on the input, because the feed-forward weights that
only meet zeros are not read (see below). The result does not.

Resources: 188 DSP48E1, 51,947 slice LUTs, 114.5 BRAM tiles; timing met
(WNS +0.038 ns) with the unmodified `build_SoC.tcl`.

The whole design, including every DSP in the NPU, runs on the single platform
clock. The NPU contains no MMCM / PLL and no second clock.

Baseline (software only): ~52.6 G cycles / 810 s per inference.

### Custom memory layout
**This project uses a custom memory layout.** The original
`bert_medium_int8.tflite` is used unmodified, but inside a fused attention
block Q / K / V, the scores and the softmax output are kept in static scratch
buffers (`sw/project/aaml_fuse.cc`) in head-major, 128-byte-row format instead
of the TFLM arena layout, and the intermediate tensors of fused operators are
not materialised. The weights of the second feed-forward layer of every encoder
block (512 x 2048) are kept a second time in DDR (`g_wg`, 8 MB in `.bss`),
grouped by input column: `W'[n / 32][k][n % 32]`. The copy is made at start-up
from the unmodified model.

### Hardware (`Platform/hw/srcs/`)
The AXI interface ports are unchanged.
- `NPU.v` - top level: CUSTOM-0 command decoder, AXI port sharing.
- `mm_array.v`, `fc_pe.v` - 128-PE 1-D systolic matrix-multiply array
  (FullyConnected and BatchMatMul). Each PE has one DSP48 working on two packed
  weight columns = 2 int8 MACs per clock. The multipliers run every clock; the
  systolic shift, issue and drain logic advances every second clock through an
  ordinary clock enable (`en`), so the array consumes one 32-bit weight word per
  two clocks. Two
  drain chains and two requantisers; outputs can be written strided or
  transposed, which removes the RESHAPE / TRANSPOSE operators. Products with one
  input row use a separate 4-MAC unit that takes one weight word per clock.
- `mm_array.v`, zero-column skipping for the feed-forward block (exact). The
  first FullyConnected ends with a ReLU, and on average about 60 % of its 2048
  output columns are zero in all rows. The hardware records which columns are
  not (one bit per column, taken from the final int8 results of this inference).
  A column that equals the zero point in every row adds exactly 0 to every sum
  of the second FullyConnected, whatever the weights are, so
  - only the remaining columns enter the array,
  - only their weights are read, from the grouped copy (up to 1024 columns;
    above that all weights are read and the others dropped on arrival),
  - the input is not read back: its live columns are written to free space in the
    PE memories while the first layer stores its result (up to 1532 columns).
- `fc_requant.v`, `mbqm.v` - bit-exact TFLM MultiplyByQuantizedMultiplier.
- `ln_unit.v` - residual ADD + LayerNorm (11 TFLite operators) in one pass. One
  operand may be a single row that is used for all rows.
- `sm_unit.v` - attention score scaling, mask and softmax.
- `cp_unit.v` - strided word-copy DMA (embedding GATHER, row broadcast).
- CPU, `sources_1/imports/` - timing only, the instruction set behaviour is
  unchanged:
  - `lB_queue.v`: the write enable of the instruction-queue storage no longer
    depends on the D-cache hit / branch logic.
  - `Backend_top.v`: a memory access behind another one always waits for it, as it
    did behind a cache miss (the D-cache hit signal is not used for this).
  - `RAS.v`: returns are not predicted; they resolve in EX like other JALRs.

### Software
- `Platform/sw/project/aaml_fuse.cc` - operator fusion. All kernels are
  registered through a wrapper; at start-up the graph is pattern-matched into
  17 LayerNorm and 8 self-attention macros. Every macro is bit-exact with the
  reference kernels, and anything that does not match runs its normal kernel.
  Two further exact reductions (287.0 ms -> 227.0 ms per inference together, measured at 65 MHz without the
  zero-column skipping):
  - **Constant attention.** In layers 0, 2, 3, 5, 6 and 7 the quantised score
    chain (scale, mask, clamp) gives one value for every possible int8 score, so
    the softmax output cannot depend on Q or K. Q, K and Q x K^T are skipped, one
    probability row and one output row are computed, and the LayerNorm unit uses
    the projected row for all tokens. Whether a layer qualifies is decided by evaluating all
    256 score codes, and the mask is checked again in every inference; otherwise
    the full attention runs. No assumption is made about the input text.
  - **[CLS]-only tail.** The classifier reads token 0 only (STRIDED_SLICE), so
    the last projection, LayerNorms and feed-forward block compute one row. This
    is applied only if no intermediate result is used outside that block.
- **Extra work before inference.** `aaml_fuse_finalize()` is called once after
  `AllocateTensors()`, outside the measured inference. It matches the graph,
  builds the constant tables (LayerNorm, softmax and the 256-entry score tables)
  and makes the grouped copy of the 8 second feed-forward weight matrices.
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
  `NPU.v`; every operator output that is still produced is compared (random AXI timing; for
  the one-row results above, the row that is produced). The script runs the 5
  public cases and 3 random inputs with random sequence lengths; this version was
  also checked with 14 more random inputs, all without a mismatch.
  `NOFUSE=1` checks the NPU calls inside the kernels instead of the macros.
- `Platform/hw/sim/run_tests.sh` - Verilator unit regression of the
  matrix-multiply array and the copy unit (34 cases), and 20 feed-forward pairs
  with 0 to 2048 live columns, including the limits above (random AXI timing).
- `Platform/sw/host_tests/run.sh` - host tests of the kernel patches.
- `Platform/sw/tools/board_run.py` - non-interactive board runner.
