// Bit-exactness of aaml_mean::MeanRequant against the float formula of
// reference_ops::QuantizedMeanOrSum (mean case), exhaustive over int8 row sums.
#include <cstdio>
#include <cstdlib>
#include <vector>

#define AAML_MEAN_COUNT
#include "tensorflow/lite/kernels/internal/reference/aaml_mean.h"

using namespace tflite;
long long tflite::aaml_mean::g_aaml_mean_fallbacks = 0;

static uint32_t rs = 12345;
static uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }

int main() {
  int fails = 0, sets = 0, fast_sets = 0;
  long long fallback_rows = 0, rows = 0;
  const size_t ns[] = {512, 64, 2048, 128, 1, 500};
  for (int it = 0; it < 600; ++it) {
    const size_t n = ns[it % 6];
    // scales over several decades, zero points over the int8 range
    float in_scale = (float)(0.001 + (rnd() % 100000) / 1000.0 * ((it % 3) ? 0.01 : 1.0));
    float out_scale = (float)(0.001 + (rnd() % 100000) / 1000.0 * ((it % 5) ? 0.01 : 1.0));
    int zp_in = (int)(rnd() % 256) - 128, zp_out = (int)(rnd() % 256) - 128;
    if (it % 7 == 0) zp_in = 0;
    if (it >= 400) {   // LayerNorm-like: large scale ratio, cancelling bias
      in_scale = (float)(0.01 + (rnd() % 1000) / 10000.0);
      out_scale = (float)(0.0002 + (rnd() % 1000) / 1000000.0);
    }
    const float scale = in_scale / out_scale;
    const float bias = -zp_in * scale;
    const long long lo = -128LL * (long long)n, hi = 127LL * (long long)n;
    const long long step = (hi - lo) > 300000 ? (hi - lo) / 300000 : 1;
    std::vector<int32_t> sums;
    for (long long v = lo; v <= hi; v += step) sums.push_back((int32_t)v);
    std::vector<int8_t> got(sums.size());
    ++sets;
    if (!aaml_mean::MeanRequant<int8_t, int32_t>(sums.data(), sums.size(), n, scale, bias,
                                                 zp_out, got.data()))
      continue;
    ++fast_sets;
    const long long fb_after_fast = aaml_mean::g_aaml_mean_fallbacks;
    fallback_rows += fb_after_fast;
    for (size_t i = 0; i < sums.size(); ++i) {
      const int8_t ref = aaml_mean::FloatRow<int8_t, int32_t>(sums[i], n, scale, bias, zp_out);
      ++rows;
      if (got[i] != ref) {
        if (fails < 10)
          printf("FAIL n=%zu scale=%.9g bias=%.9g zp=%d sum=%d got %d ref %d\n", n, scale,
                 bias, zp_out, sums[i], got[i], ref);
        ++fails;
      }
    }
    aaml_mean::g_aaml_mean_fallbacks = 0;
  }
  printf("mean fast path: %lld of %lld rows fell back to float\n", fallback_rows, rows);
  printf(fails ? "MEAN TEST FAILED (%d)\n"
               : "MEAN TEST PASS (%d failures, %d/%d param sets on fast path, %lld rows)\n",
         fails, fast_sets, sets, rows);
  (void)fallback_rows;
  return fails != 0;
}
