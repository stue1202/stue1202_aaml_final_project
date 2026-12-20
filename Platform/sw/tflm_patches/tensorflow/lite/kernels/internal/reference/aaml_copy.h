#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_COPY_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_COPY_H_

// AAML final project: word-wise memory copy. newlib's memcpy on this platform
// copies byte by byte (~5.5 cycles/byte); this moves 32 bytes per iteration
// when source and destination share the same alignment.

#include <stddef.h>
#include <stdint.h>

#include "npu_fc.h"

namespace tflite {

// keep GCC from turning the loops back into a memcpy() call
__attribute__((optimize("no-tree-loop-distribute-patterns")))
inline void AamlCopy(void* dst, const void* src, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  // large word-aligned copies go to the NPU copy unit (rows of 1024 words)
  if (n >= 1024 && ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0)) {
    const size_t w = n >> 2;
    const size_t full = w >> 10, rem = w & 1023u;
    bool ok = true;
    if (full)
      ok = npu_copy3d(s, d, 1024, (int)full, 1, 4096, 4096, 0, 0);
    if (ok && rem)
      ok = npu_copy3d(s + (full << 12), d + (full << 12), (int)rem, 1, 1, 0, 0,
                      0, 0);
    if (ok) {
      d += w << 2; s += w << 2; n &= 3u;
      while (n--) *d++ = *s++;
      return;
    }
    // unsupported (e.g. overlap): CPU copy below. A partially done NPU copy
    // is harmless because the CPU copy rewrites everything.
  }
  if ((((uintptr_t)d ^ (uintptr_t)s) & 3u) == 0) {
    while (n && ((uintptr_t)d & 3u)) { *d++ = *s++; --n; }
    uint32_t* dw = reinterpret_cast<uint32_t*>(d);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(s);
    while (n >= 32) {
      const uint32_t a0 = sw[0], a1 = sw[1], a2 = sw[2], a3 = sw[3];
      const uint32_t a4 = sw[4], a5 = sw[5], a6 = sw[6], a7 = sw[7];
      dw[0] = a0; dw[1] = a1; dw[2] = a2; dw[3] = a3;
      dw[4] = a4; dw[5] = a5; dw[6] = a6; dw[7] = a7;
      dw += 8; sw += 8; n -= 32;
    }
    while (n >= 4) { *dw++ = *sw++; n -= 4; }
    d = reinterpret_cast<uint8_t*>(dw);
    s = reinterpret_cast<const uint8_t*>(sw);
  }
  while (n--) *d++ = *s++;
}

}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_COPY_H_
