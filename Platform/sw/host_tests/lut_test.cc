// Host equivalence test: AAML LUT fast paths vs. TFLM reference templates.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
using namespace tflite;
static uint32_t rs = 12345;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int rint_(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }
static void fill(std::vector<int8_t>& v, int lo = -128, int hi = 127) { for (auto& x : v) x = (int8_t)rint_(lo, hi); }
static int fails = 0;
static RuntimeShape mk(std::vector<int32_t> d) { return RuntimeShape((int)d.size(), d.data()); }
static void cmp(const char* what, const std::vector<int8_t>& a, const std::vector<int8_t>& b) {
  size_t bad = 0; for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  if (bad) { printf("FAIL %s: %zu/%zu differ\n", what, bad, a.size()); ++fails; }
}
int main() {
  // ---------------- softmax ----------------
  for (int t = 0; t < 40; ++t) {
    SoftmaxParams p;
    double beta = 1.0, in_scale = (rint_(1, 4000)) / 10000.0;
    int32_t mult; int shift;
    PreprocessSoftmaxScaling(beta, in_scale, 5, &mult, &shift);
    p.input_multiplier = mult; p.input_left_shift = shift;
    p.diff_min = -1 * CalculateInputRadius(5, shift);
    RuntimeShape sh = mk({1, 8, 125, 125});
    std::vector<int8_t> in(sh.FlatSize()), o1(in.size()), o2(in.size());
    if (t % 3 == 0) fill(in, -128, -100); else if (t % 3 == 1) fill(in, -20, 20); else fill(in);
    reference_ops::Softmax<int8_t, int8_t>(p, sh, in.data(), sh, o1.data());
    reference_ops::Softmax(p, sh, in.data(), sh, o2.data());
    cmp("softmax", o1, o2);
  }
  // ---------------- add / mul broadcast ----------------
  for (int t = 0; t < 60; ++t) {
    ArithmeticParams p;
    p.input1_offset = rint_(-127, 128); p.input2_offset = rint_(-127, 128);
    p.output_offset = rint_(-128, 127);
    p.left_shift = 20;
    p.input1_multiplier = rint_(1 << 30, 0x7fffffff); p.input1_shift = rint_(-12, 0);
    p.input2_multiplier = rint_(1 << 30, 0x7fffffff); p.input2_shift = rint_(-12, 0);
    p.output_multiplier = rint_(1 << 30, 0x7fffffff); p.output_shift = rint_(-22, 0);
    p.quantized_activation_min = (t & 1) ? p.output_offset : -128; if (p.quantized_activation_min < -128) p.quantized_activation_min = -128;
    p.quantized_activation_max = 127;
    RuntimeShape full = mk({1, 8, 125, 125});
    RuntimeShape shapes2[3] = {mk({}), mk({1, 1, 1, 125}), mk({1})};
    for (int k = 0; k < 3; ++k) for (int swap = 0; swap < 2; ++swap) {
      const RuntimeShape& s1 = swap ? shapes2[k] : full;
      const RuntimeShape& s2 = swap ? full : shapes2[k];
      std::vector<int8_t> a(s1.FlatSize()), b(s2.FlatSize()), o1(full.FlatSize()), o2(full.FlatSize());
      fill(a); fill(b);
      if (k == 1) { auto& v = swap ? a : b; for (size_t i = 0; i < v.size(); ++i) v[i] = (t % 2) ? (int8_t)rint_(-128, 127) : (i < 40 ? 3 : -128); }
      // add
      reference_integer_ops::BroadcastBinaryFunction4DSlow(p, s1, a.data(), s2, b.data(), full, o1.data(),
          reference_integer_ops::CheckArithmeticParams, reference_integer_ops::AddFunc);
      reference_integer_ops::BroadcastAdd4DSlow(p, s1, a.data(), s2, b.data(), full, o2.data());
      cmp("add", o1, o2);
      // mul (shift for mul is a general MBQM shift)
      ArithmeticParams q = p; q.output_shift = rint_(-14, 0);
      reference_integer_ops::BroadcastMul4DSlow<int8_t>(q, s1, a.data(), s2, b.data(), full, o1.data());
      reference_integer_ops::BroadcastMul4DSlow(q, s1, a.data(), s2, b.data(), full, o2.data());
      cmp("mul", o1, o2);
    }
  }
  printf(fails ? "LUT TEST FAILED (%d)\n" : "LUT TEST PASS (%d failures)\n", fails);
  return fails != 0;
}
