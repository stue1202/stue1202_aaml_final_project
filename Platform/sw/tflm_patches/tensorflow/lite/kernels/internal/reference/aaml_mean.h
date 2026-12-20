#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_MEAN_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_MEAN_H_

// AAML final project: integer evaluation of the float requantisation in
// reference_ops::QuantizedMeanOrSum (mean case), bit-exact with it.
//
// The reference computes per output (all float, rv32im has no FPU):
//   r = clamp(round(float(sum) / N * scale + bias) + zp_out)
// with scale = in_scale / out_scale and bias = -zp_in * scale (both float).
// When N is a power of two, m = float(sum) / N is exact; p = fl(m * scale)
// and fl(p + bias) each add at most 2^-24 relative error, so the reference
// value differs from the exact x = m * scale + bias by at most
// (|m * scale| + |x|) * 2^-24 (plus a negligible second-order term).
// x is evaluated exactly in 64-bit fixed point; a row whose x lies within
// twice that bound of a rounding boundary (k + 0.5) falls back to the float
// formula, so the result always equals the reference.

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <limits>

#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"

namespace tflite {
namespace aaml_mean {

// f == m * 2^e exactly (finite f only)
inline bool FloatParts(float f, int64_t* m, int* e) {
  uint32_t u;
  memcpy(&u, &f, 4);
  int ex = (int)((u >> 23) & 0xFF);
  uint32_t man = u & 0x7FFFFFu;
  if (ex == 0xFF) return false;
  if (ex == 0) ex = 1; else man |= 0x800000u;
  *e = ex - 127 - 23;
  *m = (u >> 31) ? -(int64_t)man : (int64_t)man;
  return true;
}

#ifdef AAML_MEAN_COUNT
extern long long g_aaml_mean_fallbacks;
#endif

template <typename T, typename U>
inline T FloatRow(U sum, size_t n, float scale, float bias, int32_t zp_out) {
#ifdef AAML_MEAN_COUNT
  ++g_aaml_mean_fallbacks;
#endif
  float float_mean = static_cast<float>(sum) / static_cast<float>(n);
  float result = TfLiteMin(
      TfLiteRound(float_mean * scale + bias) + zp_out,
      static_cast<float>(std::numeric_limits<T>::max()));
  result = TfLiteMax(result, static_cast<float>(std::numeric_limits<T>::min()));
  return static_cast<T>(result);
}

// Returns false if the parameters are outside the fast path (caller then runs
// the reference loop).
template <typename T, typename U>
inline bool MeanRequant(const U* temp_sum, size_t num_outputs, size_t n,
                        float scale, float bias, int32_t zp_out, T* out) {
  if (n == 0 || (n & (n - 1)) != 0 || n > (1u << 20)) return false;
  int lg = 0;
  while ((size_t(1) << lg) < n) ++lg;
  int64_t ms, mb;
  int es, eb;
  if (!FloatParts(scale, &ms, &es) || !FloatParts(bias, &mb, &eb)) return false;
  if (ms <= 0) return false;
  const int e1 = es - lg;
  const int e0 = (mb != 0 && eb < e1) ? eb : e1;
  const int sh1 = e1 - e0;
  const int sh2 = (mb != 0) ? eb - e0 : 0;
  const int F = -e0;
  if (sh1 > 16 || sh2 > 36 || F < 14 || F > 50) return false;
  const int64_t b_fix = (mb != 0) ? (mb << sh2) : 0;
  const int64_t half = int64_t(1) << (F - 1);
  const int64_t fmask = (int64_t(1) << F) - 1;
  // |s * ms| < 2^(61 - sh1) keeps (s * ms) << sh1 inside int64 (ms < 2^24)
  const int64_t s_lim = int64_t(1) << std::min(24, 37 - sh1);
  const int32_t qmin = std::numeric_limits<T>::min();
  const int32_t qmax = std::numeric_limits<T>::max();
  for (size_t i = 0; i < num_outputs; ++i) {
    const int64_t s = (int64_t)temp_sum[i];
    if (s > s_lim || s < -s_lim) {
      out[i] = FloatRow<T, U>(temp_sum[i], n, scale, bias, zp_out);
      continue;
    }
    const int64_t t1 = (s * ms) << sh1;            // sum * scale / N * 2^F
    const int64_t t = t1 + b_fix;                  // x * 2^F
    const int64_t a = t >= 0 ? t : -t;
    const int64_t a1 = t1 >= 0 ? t1 : -t1;
    int64_t d = (a & fmask) - half;
    if (d < 0) d = -d;
    // a, a1 < 2^62 (s_lim / sh2 bounds), so the sum cannot overflow
    if (d <= ((a1 + a) >> 23) + 2) {
      out[i] = FloatRow<T, U>(temp_sum[i], n, scale, bias, zp_out);
      continue;
    }
    int64_t q = (a + half) >> F;                   // round half away from 0
    if (t < 0) q = -q;
    int32_t r = (int32_t)q + zp_out;
    r = std::min(std::max(r, qmin), qmax);
    out[i] = static_cast<T>(r);
  }
  return true;
}

}  // namespace aaml_mean
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_AAML_MEAN_H_
