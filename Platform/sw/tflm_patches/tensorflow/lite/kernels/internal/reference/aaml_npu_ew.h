#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_

// AAML final project: offload int8 elementwise ops and last-axis sums to the
// NPU's elementwise unit (hw/srcs/ew_unit.v).  Every helper returns false when
// the op cannot be expressed for the unit; callers then run the reference
// code unchanged.

#include <stdint.h>

#include "npu_fc.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {

// Map (input1, input2) -> output onto the unit's R x D view.
inline bool AamlEwCanon(const RuntimeShape& s1, const RuntimeShape& s2,
                        const RuntimeShape& so, int* rows, int* cols,
                        int* mode1, int* mode2) {
  const int no = so.FlatSize();
  if (no < 64) return false;  // not worth the launch overhead
  const int dc = so.DimensionsCount();
  const int d = dc > 0 ? so.Dims(dc - 1) : 1;
  if (d < 1 || d > 2048) return false;
  const int r = no / d;
  if (r < 1 || r > 4095) return false;
  struct M {
    static bool mode(const RuntimeShape& s, int no, int r, int d, int* m) {
      const int n = s.FlatSize();
      const int sdc = s.DimensionsCount();
      const int last = sdc > 0 ? s.Dims(sdc - 1) : 1;
      if (n == no) { *m = kNpuEwFull; return true; }      // same shape
      if (n == 1) { *m = kNpuEwScalar; return true; }
      if (n == d && last == d) { *m = kNpuEwCol; return true; }   // [.., D]
      if (n == r && last == 1 && r <= 2048) {             // [.., R, 1]
        *m = kNpuEwRow;
        return true;
      }
      return false;
    }
  };
  if (!M::mode(s1, no, r, d, mode1) || !M::mode(s2, no, r, d, mode2))
    return false;
  *rows = r;
  *cols = d;
  return true;
}

// ADD / SUB / SQDIFF (TFLM *SmallerThanOneExp scaling) or MUL.
inline bool AamlEwBinary(int op, const ArithmeticParams& p,
                         const RuntimeShape& s1, const int8_t* d1,
                         const RuntimeShape& s2, const int8_t* d2,
                         const RuntimeShape& so, int8_t* out) {
  if (!NPU_FC_AVAILABLE) return false;
  int rows, cols, m1, m2;
  if (!AamlEwCanon(s1, s2, so, &rows, &cols, &m1, &m2)) return false;
  if (op != kNpuEwMul &&
      (p.input1_shift > 0 || p.input2_shift > 0 || p.output_shift > 0 ||
       p.left_shift < 0 || p.left_shift > 31))
    return false;
  NpuEwQuant q;
  q.o1 = p.input1_offset;
  q.o2 = p.input2_offset;
  q.ls = (op == kNpuEwMul) ? 0 : p.left_shift;
  q.m1 = p.input1_multiplier;
  q.sh1 = p.input1_shift;
  q.m2 = p.input2_multiplier;
  q.sh2 = p.input2_shift;
  q.mo = p.output_multiplier;
  q.sho = p.output_shift;
  q.oo = p.output_offset;
  q.amin = p.quantized_activation_min;
  q.amax = p.quantized_activation_max;
  npu_cbo_clean_range(d1, (uint32_t)s1.FlatSize());
  npu_cbo_clean_range(d2, (uint32_t)s2.FlatSize());
  npu_cbo_flush_range(out, (uint32_t)so.FlatSize());
  npu_ew_run(op, d1, m1, d2, m2, out, rows, cols, q);
  return true;
}

// temp_sum[r] = sum_c in[r * cols + c]  (int8 -> int32), first stage of MEAN.
inline bool AamlEwRowSum(const int8_t* in, int rows, int cols, int32_t* out) {
  if (!NPU_FC_AVAILABLE) return false;
  if (rows < 1 || rows > 4095 || cols < 1 || cols > 2048) return false;
  if ((uintptr_t)out & 3) return false;
  if (rows * cols < 64) return false;
  NpuEwQuant q = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  npu_cbo_clean_range(in, (uint32_t)(rows * cols));
  npu_cbo_flush_range(out, (uint32_t)(rows * 4));
  npu_ew_run(kNpuEwRowSum, in, kNpuEwFull, in, kNpuEwFull, out, rows, cols, q);
  return true;
}
// [batches][rows][cols] int8 -> [batches][cols][rows] on the elementwise unit:
// a multiply by a constant 1 with identity requantisation (MBQM(2x, 2^30) =
// x), reading A transposed. Each launch preloads up to 4093 bytes of source
// rows into the unit's operand buffer.
inline bool AamlEwTranspose2D(const int8_t* src, int8_t* dst, int batches,
                              int rows, int cols) {
  if (!NPU_FC_AVAILABLE) return false;
  if (batches < 1 || rows < 2 || cols < 1 || cols > 4093 || rows > 65535)
    return false;
  int chunk = 4093 / cols;           // source rows per launch
  if (chunk > 2048) chunk = 2048;    // output row length limit
  if (chunk < 1) return false;
  static const int8_t kOne = 1;
  const NpuEwQuant q = {0, 0, 0, 0, 0, 0, 0, 1 << 30, 1, 0, -128, 127};
  const uint32_t total = (uint32_t)batches * (uint32_t)rows * (uint32_t)cols;
  npu_cbo_clean_range(src, total);
  npu_cbo_flush_range(dst, total);
  for (int b = 0; b < batches; ++b) {
    const int8_t* s = src + (size_t)b * rows * cols;
    int8_t* d = dst + (size_t)b * rows * cols;
    for (int t0 = 0; t0 < rows; t0 += chunk) {
      const int n = rows - t0 < chunk ? rows - t0 : chunk;
      npu_ew_run(kNpuEwMul, s + (size_t)t0 * cols, kNpuEwFull, &kOne,
                 kNpuEwScalar, d + t0, cols, n, q, rows, true);
    }
  }
  return true;
}

template <typename T, typename U>
inline bool AamlEwRowSum(const T*, int, int, U*) {
  return false;  // only int8 -> int32 is offloaded
}

}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_
