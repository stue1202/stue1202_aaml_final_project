#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_

// AAML final project: hooks for offloading single elementwise operators.
// The NPU now executes fused operator groups (sw/project/aaml_fuse.cc), so
// there is no single-operator elementwise unit any more; every helper returns
// false and the callers run the reference code unchanged.

#include <stdint.h>

#include "npu_fc.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {

enum NpuEwOp { kNpuEwAdd = 0, kNpuEwSub = 1, kNpuEwMul = 2, kNpuEwSqd = 3 };

template <typename T>
inline bool AamlEwBinary(int, const ArithmeticParams&, const RuntimeShape&,
                         const T*, const RuntimeShape&, const T*,
                         const RuntimeShape&, T*) {
  return false;
}
template <typename T, typename U>
inline bool AamlEwRowSum(const T*, int, int, U*) {
  return false;
}
inline bool AamlEwTranspose2D(const int8_t*, int8_t*, int, int, int) {
  return false;
}

}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_NPU_EW_H_
