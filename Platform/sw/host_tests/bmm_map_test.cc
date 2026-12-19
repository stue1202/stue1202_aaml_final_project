// Host test: the NPU's matrix-product semantics, with the operand mapping used
// in batch_matmul.cc EvalInt8, reproduce reference_ops::BatchMatMul exactly.
#include <cstdio>
#include <vector>
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
using namespace tflite;
static uint32_t rs = 777;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int ri(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }
static RuntimeShape mk(std::vector<int32_t> d) { return RuntimeShape((int)d.size(), d.data()); }

// NPU model: Y[m][n] = clamp(MBQM(sum (X[m][k]+io)*(W[n][k]+wo)) + oo)
static void npu_model(const int8_t* x, const int8_t* w, int8_t* y, int M, int K, int N,
                      const FullyConnectedParams& p) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k)
        acc += (x[m * K + k] + p.input_offset) * (w[n * K + k] + p.weights_offset);
      int32_t v = MultiplyByQuantizedMultiplier(acc, p.output_multiplier, p.output_shift) + p.output_offset;
      v = std::max(v, p.quantized_activation_min);
      v = std::min(v, p.quantized_activation_max);
      y[m * N + n] = (int8_t)v;
    }
}

int main() {
  int fails = 0;
  const int shapes[2][3] = {{125, 64, 125}, {125, 125, 64}};   // M K N per head
  for (int t = 0; t < 6; ++t) {
    const int M = shapes[t % 2][0], K = shapes[t % 2][1], N = shapes[t % 2][2], B = 8;
    FullyConnectedParams p;
    p.input_offset = ri(-127, 128); p.weights_offset = ri(-127, 128);
    p.output_offset = ri(-128, 127); p.output_multiplier = ri(1 << 30, 0x7fffffff);
    p.output_shift = ri(-14, -6); p.quantized_activation_min = -128; p.quantized_activation_max = 127;
    std::vector<int8_t> x(B * M * K), w(B * N * K), y_ref(B * M * N), y_npu(B * M * N);
    for (auto& v : x) v = (int8_t)ri(-128, 127);
    for (auto& v : w) v = (int8_t)ri(-128, 127);
    // shapes exactly as EvalInt8 receives them: lhs swapped [1,B,K,M], rhs [1,B,N,K]
    RuntimeShape lhs_shape = mk({1, B, K, M}), rhs_shape = mk({1, B, N, K}), out_shape = mk({1, B, M, N});
    reference_ops::BatchMatMul<int8_t, int32_t>(p, rhs_shape, w.data(), lhs_shape, x.data(),
                                                out_shape, y_ref.data());
    for (int b = 0; b < B; ++b)
      npu_model(x.data() + b * M * K, w.data() + b * N * K, y_npu.data() + b * M * N, M, K, N, p);
    size_t bad = 0;
    for (size_t i = 0; i < y_ref.size(); ++i) bad += y_ref[i] != y_npu[i];
    if (bad) { printf("FAIL M=%d K=%d N=%d: %zu differ\n", M, K, N, bad); ++fails; }
  }
  printf(fails ? "BMM MAP TEST FAILED\n" : "BMM MAP TEST PASS\n");
  return fails != 0;
}
