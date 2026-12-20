// Host test: the patched TFLM int8 elementwise kernels, running on a C++
// model of the NPU (NPU_HOST_MODEL), produce exactly the reference outputs.
// This checks the kernel-side mapping (operand modes, R x D view, parameters).
// The model itself follows hw/srcs/ew_unit.v, which tb_npu.cpp checks against
// an independent Python golden model.
#include <cstdio>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"

using namespace tflite;

// ---------------- NPU model ----------------
static int32_t mbqm(int32_t x, int32_t m, int s) {
  return MultiplyByQuantizedMultiplier(x, m, s);
}
static int8_t clamp8(int32_t v, int32_t lo, int32_t hi) {
  return (int8_t)std::min(std::max(v, lo), hi);
}

static struct { int m, k, n; int32_t io, wo, oo, mult; int sh; int32_t lo, hi; bool hb; } mmc;
void npu_host_mm_config(int m, int k, int n, int32_t io, int32_t wo, int32_t oo,
                        int32_t mult, int sh, int32_t lo, int32_t hi, bool hb) {
  mmc = {m, k, n, io, wo, oo, mult, sh, lo, hi, hb};
}
void npu_host_mm_launch(const int8_t* x, const int8_t* w, const int32_t* b, int8_t* y) {
  for (int i = 0; i < mmc.m; ++i)
    for (int j = 0; j < mmc.n; ++j) {
      int32_t acc = 0;
      for (int k = 0; k < mmc.k; ++k) acc += (x[i * mmc.k + k] + mmc.io) * (w[j * mmc.k + k] + mmc.wo);
      if (mmc.hb) acc += b[j];
      y[i * mmc.n + j] = clamp8(mbqm(acc, mmc.mult, mmc.sh) + mmc.oo, mmc.lo, mmc.hi);
    }
}
void npu_host_ew_run(int op, const void* av, int ma, const void* bv, int mb, void* yv,
                     int rows, int cols, const NpuEwQuant& q, int ystride, bool a_trn) {
  const int ys = ystride ? ystride : cols;
  const int8_t* a = (const int8_t*)av;
  const int8_t* b = (const int8_t*)bv;
  if (op == kNpuEwSm1) {                 // {sum T[max - x], max} per row
    const int32_t* t = (const int32_t*)bv;
    int32_t* y = (int32_t*)yv;
    for (int r = 0; r < rows; ++r) {
      int mx = -128;
      for (int c = 0; c < cols; ++c) mx = std::max(mx, (int)a[r * cols + c]);
      int32_t s = 0;
      for (int c = 0; c < cols; ++c) s += t[(mx - a[r * cols + c]) & 0xFF];
      y[2 * r] = s;
      y[2 * r + 1] = mx;
    }
    return;
  }
  if (op == kNpuEwSm2) {                 // clamp(MBQM(E[max - x], scale, -exp) + oo)
    const int32_t* e = (const int32_t*)bv;
    const int32_t* prm = e + 256;
    int8_t* y = (int8_t*)yv;
    for (int r = 0; r < rows; ++r) {
      const int32_t scale = prm[2 * r];
      const int ex = prm[2 * r + 1] & 0xFF;
      const int mx = (int8_t)((prm[2 * r + 1] >> 8) & 0xFF);
      for (int c = 0; c < cols; ++c)
        y[r * cols + c] = clamp8(mbqm(e[(mx - a[r * cols + c]) & 0xFF], scale, -ex) + q.oo,
                                 q.amin, q.amax);
    }
    return;
  }
  if (op == kNpuEwRowSum) {
    int32_t* y = (int32_t*)yv;
    for (int r = 0; r < rows; ++r) {
      int32_t s = 0;
      for (int c = 0; c < cols; ++c) s += a[r * cols + c];
      y[r] = s;
    }
    return;
  }
  int32_t t1[256], t2[256];
  for (int v = -128; v < 128; ++v) {
    t1[v + 128] = mbqm((int32_t)((uint32_t)(v + q.o1) << q.ls), q.m1, q.sh1);
    t2[v + 128] = mbqm((int32_t)((uint32_t)(v + q.o2) << q.ls), q.m2, q.sh2);
  }
  auto at = [&](const int8_t* p, int md, int r, int c) {
    return md == kNpuEwFull ? p[r * cols + c] : md == kNpuEwRow ? p[r]
         : md == kNpuEwCol ? p[c] : p[0];
  };
  auto at_a = [&](int r, int c) { return a_trn ? a[c * rows + r] : at(a, ma, r, c); };
  int8_t* y = (int8_t*)yv;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const int x = at_a(r, c), z = at(b, mb, r, c);
      int32_t raw;
      if (op == kNpuEwAdd) raw = t1[x + 128] + t2[z + 128];
      else if (op == kNpuEwSub) raw = t1[x + 128] - t2[z + 128];
      else if (op == kNpuEwSqd) { int32_t d = t1[x + 128] - t2[z + 128]; raw = d * d; }
      else raw = (x + q.o1) * (z + q.o2);
      y[r * ys + c] = clamp8(mbqm(raw, q.mo, q.sho) + q.oo, q.amin, q.amax);
    }
}

// ---------------- test helpers ----------------
static uint32_t rs = 4242;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int ri(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }
static RuntimeShape mk(std::vector<int32_t> d) { return RuntimeShape((int)d.size(), d.data()); }
static std::vector<int8_t> rv(int n) { std::vector<int8_t> v(n); for (auto& x : v) x = (int8_t)ri(-128, 127); return v; }
static int fails = 0, checks = 0;
static void cmp(const char* what, const std::vector<int8_t>& a, const std::vector<int8_t>& b) {
  ++checks;
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  if (bad) { printf("FAIL %s: %zu/%zu differ\n", what, bad, a.size()); ++fails; }
}
static ArithmeticParams addp(int ls) {
  ArithmeticParams p;
  p.input1_offset = ri(-127, 128); p.input2_offset = ri(-127, 128); p.output_offset = ri(-128, 127);
  p.left_shift = ls;
  p.input1_multiplier = ri(1 << 30, 0x7fffffff); p.input1_shift = ri(-3, 0);
  p.input2_multiplier = ri(1 << 30, 0x7fffffff); p.input2_shift = ri(-3, 0);
  p.output_multiplier = ri(1 << 30, 0x7fffffff); p.output_shift = (ls == 20) ? ri(-22, -16) : ri(-24, -14);
  p.quantized_activation_min = -128; p.quantized_activation_max = 127;
  return p;
}
// replica of squared_difference.cc SquaredDifference (kernel-local in TFLM)
static int8_t sqd_ref(int8_t x, int8_t y, const ArithmeticParams& p) {
  const int32_t a = (p.input1_offset + x) * (1 << p.left_shift);
  const int32_t b = (p.input2_offset + y) * (1 << p.left_shift);
  const int32_t sa = MultiplyByQuantizedMultiplierSmallerThanOneExp(a, p.input1_multiplier, p.input1_shift);
  const int32_t sb = MultiplyByQuantizedMultiplierSmallerThanOneExp(b, p.input2_multiplier, p.input2_shift);
  const int32_t d = sa - sb;
  const int32_t o = MultiplyByQuantizedMultiplierSmallerThanOneExp(d * d, p.output_multiplier, p.output_shift) + p.output_offset;
  return clamp8(o, p.quantized_activation_min, p.quantized_activation_max);
}

int main() {
  const RuntimeShape ln = mk({1, 125, 512}), row = mk({1, 125, 1}), col = mk({512}), scl = mk({});
  const RuntimeShape att = mk({1, 8, 125, 125}), mask = mk({1, 1, 1, 125});
  for (int t = 0; t < 8; ++t) {
    // ---- ADD: full+full, row, col, scalar, attention mask
    {
      ArithmeticParams p = addp(20);
      auto a = rv(64000), b = rv(64000);
      std::vector<int8_t> o1(64000), o2(64000);
      reference_integer_ops::AddElementwise(64000, p, a.data(), b.data(), o1.data());
      reference_integer_ops::Add(p, ln, a.data(), ln, b.data(), ln, o2.data());
      cmp("add full", o1, o2);
      const RuntimeShape* s2s[3] = {&row, &col, &scl};
      for (int k = 0; k < 3; ++k) {
        auto v = rv(s2s[k]->FlatSize());
        reference_integer_ops::BroadcastBinaryFunction4DSlow(p, ln, a.data(), *s2s[k], v.data(), ln, o1.data(),
            reference_integer_ops::CheckArithmeticParams, reference_integer_ops::AddFunc);
        reference_integer_ops::BroadcastAdd4DSlow(p, ln, a.data(), *s2s[k], v.data(), ln, o2.data());
        cmp("add bcast", o1, o2);
        reference_integer_ops::BroadcastBinaryFunction4DSlow(p, *s2s[k], v.data(), ln, a.data(), ln, o1.data(),
            reference_integer_ops::CheckArithmeticParams, reference_integer_ops::AddFunc);
        reference_integer_ops::BroadcastAdd4DSlow(p, *s2s[k], v.data(), ln, a.data(), ln, o2.data());
        cmp("add bcast swapped", o1, o2);
      }
      auto s = rv(125000), m = rv(125);
      std::vector<int8_t> q1(125000), q2(125000);
      reference_integer_ops::BroadcastBinaryFunction4DSlow(p, att, s.data(), mask, m.data(), att, q1.data(),
          reference_integer_ops::CheckArithmeticParams, reference_integer_ops::AddFunc);
      reference_integer_ops::BroadcastAdd4DSlow(p, att, s.data(), mask, m.data(), att, q2.data());
      cmp("add mask", q1, q2);
    }
    // ---- MUL: outer [R,1]x[D], row x full, full x full, scalar
    {
      ArithmeticParams p = addp(0);
      p.output_shift = ri(-12, 0);
      auto a = rv(64000), r1 = rv(125), c1 = rv(512), s1 = rv(1);
      std::vector<int8_t> o1(64000), o2(64000);
      reference_integer_ops::BroadcastMul4DSlow<int8_t>(p, row, r1.data(), col, c1.data(), ln, o1.data());
      reference_integer_ops::BroadcastMul4DSlow(p, row, r1.data(), col, c1.data(), ln, o2.data());
      cmp("mul outer", o1, o2);
      reference_integer_ops::BroadcastMul4DSlow<int8_t>(p, row, r1.data(), ln, a.data(), ln, o1.data());
      reference_integer_ops::BroadcastMul4DSlow(p, row, r1.data(), ln, a.data(), ln, o2.data());
      cmp("mul row", o1, o2);
      reference_integer_ops::BroadcastMul4DSlow<int8_t>(p, ln, a.data(), scl, s1.data(), ln, o1.data());
      reference_integer_ops::BroadcastMul4DSlow(p, ln, a.data(), scl, s1.data(), ln, o2.data());
      cmp("mul scalar", o1, o2);
      auto b = rv(64000);
      reference_integer_ops::MulElementwise(64000, p, a.data(), b.data(), o1.data());
      reference_integer_ops::Mul(p, ln, a.data(), ln, b.data(), ln, o2.data());
      cmp("mul full", o1, o2);
    }
    // ---- SUB: [D] - full (LayerNorm), full - full
    {
      ArithmeticParams p = addp(20);
      auto a = rv(64000), b = rv(64000), c1 = rv(512);
      std::vector<int8_t> o1(64000), o2(64000);
      reference_ops::BroadcastQuantSubSlow<int8_t, 5>(p, col, c1.data(), ln, a.data(), ln, o1.data());
      reference_ops::BroadcastQuantSubSlow(p, col, c1.data(), ln, a.data(), ln, o2.data());
      cmp("sub col", o1, o2);
      reference_ops::SubElementwise(64000, p, a.data(), b.data(), o1.data());
      reference_ops::Sub(p, ln, a.data(), ln, b.data(), ln, o2.data());
      cmp("sub full", o1, o2);
    }
    // ---- SQDIFF: full vs row (LayerNorm variance)
    {
      ArithmeticParams p = addp(7);
      auto a = rv(64000), r1 = rv(125);
      std::vector<int8_t> o1(64000), o2(64000);
      for (int r = 0; r < 125; ++r)
        for (int c = 0; c < 512; ++c) o1[r * 512 + c] = sqd_ref(a[r * 512 + c], r1[r], p);
      if (!AamlEwBinary(kNpuEwSqd, p, ln, a.data(), row, r1.data(), ln, o2.data())) {
        printf("FAIL sqd not offloaded\n"); ++fails;
      }
      cmp("sqd row", o1, o2);
    }
    // ---- SOFTMAX (attention shape) through the NPU passes
    {
      SoftmaxParams sp;
      int32_t mult; int shift;
      PreprocessSoftmaxScaling(1.0, ri(1, 4000) / 10000.0, 5, &mult, &shift);
      sp.input_multiplier = mult; sp.input_left_shift = shift;
      sp.diff_min = -1 * CalculateInputRadius(5, shift);
      std::vector<int8_t> in(125000), o1(125000), o2(125000);
      for (auto& v : in) v = (int8_t)ri((t & 1) ? -40 : -128, (t & 1) ? 40 : 127);
      reference_ops::Softmax<int8_t, int8_t>(sp, att, in.data(), att, o1.data());
      reference_ops::Softmax(sp, att, in.data(), att, o2.data());
      cmp("softmax", o1, o2);
    }
    // ---- MEAN over the last axis (integer path)
    {
      auto a = rv(64000);
      std::vector<int8_t> o1(125), o2(125);
      int in_dims[3] = {1, 125, 512}, out_dims[3] = {1, 125, 1}, axis[1] = {2};
      int tmp_index[3], resolved[3];
      std::vector<int32_t> temp(125);
      reference_ops::Mean<int8_t, int32_t>(a.data(), in_dims, 3, o2.data(), out_dims, 3, axis, 1, true,
                                           tmp_index, resolved, temp.data());
      for (int r = 0; r < 125; ++r) {
        int32_t s = 0;
        for (int c = 0; c < 512; ++c) s += a[r * 512 + c];
        o1[r] = (int8_t)(s / 512);
      }
      cmp("mean", o1, o2);
    }
  }
  // BMM operand transpose on the elementwise unit
  {
    const int shapes[][3] = {{8, 125, 64}, {1, 2, 1}, {3, 33, 7}, {2, 125, 125}, {1, 4000, 1}, {1, 7, 600}};
    for (const auto& sh : shapes) {
      const int bt = sh[0], rr = sh[1], cc = sh[2];
      std::vector<int8_t> src = rv(bt * rr * cc), got(bt * rr * cc, 0x5A), ref(bt * rr * cc);
      for (int b = 0; b < bt; ++b)
        for (int r = 0; r < rr; ++r)
          for (int c = 0; c < cc; ++c) ref[b * rr * cc + c * rr + r] = src[b * rr * cc + r * cc + c];
      if (!AamlEwTranspose2D(src.data(), got.data(), bt, rr, cc)) { ++checks; ++fails; printf("FAIL transpose refused %d %d %d\n", bt, rr, cc); continue; }
      cmp("ew transpose", got, ref);
    }
  }
  printf(fails ? "EW MAP TEST FAILED (%d/%d)\n" : "EW MAP TEST PASS (%d failures, %d checks)\n", fails, checks);
  return fails != 0;
}
