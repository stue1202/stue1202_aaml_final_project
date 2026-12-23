// Host test: AAML int8 block-copy Transpose and AamlCopy match the reference.
#include <cstdio>
#include <cstring>
#include <vector>
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
using namespace tflite;
#ifdef NPU_HOST_MODEL
// Model of the copy unit (hw/srcs/cp_unit.v) behind the custom instructions.
// The registers are 32 bits wide, so the test is linked as a non-PIE binary
// with its buffers in the low 4 GB.
extern "C" uint32_t npu_host_insn(int f3, int f7, uint32_t a, uint32_t b) {
  static uint32_t c[64];
  if (f3 == 3) { c[f7] = a; c[f7 + 1] = b; }
  if (f3 == 7)
    for (uint32_t p = 0; p < c[38]; ++p)
      for (uint32_t r = 0; r < c[37]; ++r)
        memcpy((void*)(uintptr_t)(c[35] + p * c[42] + r * c[40]),
               (void*)(uintptr_t)(c[34] + p * c[41] + r * c[39]), c[36] * 4);
  return 0;
}
#endif
static uint32_t rs = 99;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
int main() {
  int fails = 0, checks = 0;
  struct Case { std::vector<int32_t> dims; std::vector<int> perm; };
  const Case cases[] = {
      {{1, 125, 8, 64}, {0, 2, 1, 3}},   // BERT Q/K/V split heads
      {{1, 8, 125, 64}, {0, 2, 1, 3}},   // BERT merge heads
      {{3, 4, 5, 16}, {2, 0, 1, 3}},
      {{2, 3, 4, 5, 32}, {4, 3, 0, 1, 2}},  // last dim moves -> template
      {{6, 7, 20}, {1, 0, 2}},
      {{2, 3, 4, 17}, {1, 0, 2, 3}},     // block = 4*17 (two trailing dims)
      {{5, 9}, {1, 0}},                  // pure 2-D transpose -> template
  };
  for (const Case& c : cases) {
    RuntimeShape in((int)c.dims.size(), c.dims.data());
    std::vector<int32_t> od(c.dims.size());
    TransposeParams p;
    p.perm_count = (int8_t)c.perm.size();
    for (size_t i = 0; i < c.perm.size(); ++i) { p.perm[i] = c.perm[i]; od[i] = c.dims[c.perm[i]]; }
    RuntimeShape out((int)od.size(), od.data());
    std::vector<int8_t> x(in.FlatSize()), a(in.FlatSize()), b(in.FlatSize());
    for (auto& v : x) v = (int8_t)rnd();
    reference_ops::Transpose<int8_t>(p, in, x.data(), out, a.data());
    reference_ops::Transpose(p, in, x.data(), out, b.data());
    ++checks;
    if (a != b) { printf("FAIL transpose case %d\n", checks); ++fails; }
  }
  // AamlCopy with every alignment combination and odd sizes
  const int kBuf = 70016;
  std::vector<uint8_t> src(kBuf), dst(kBuf), ref(kBuf);
  for (auto& v : src) v = (uint8_t)rnd();
  for (int so = 0; so < 4; ++so)
    for (int d0 = 0; d0 < 4; ++d0)
      for (int n : {0, 1, 3, 4, 31, 32, 33, 100, 257, 1024, 1027, 4096,
                    5003, 12288, 64000, 70000}) {
        std::fill(dst.begin(), dst.end(), 0xAA); ref = dst;
        memcpy(&ref[d0], &src[so], n);
        AamlCopy(&dst[d0], &src[so], n);
        ++checks;
        if (dst != ref) { printf("FAIL copy so=%d do=%d n=%d\n", so, d0, n); ++fails; }
      }
  printf(fails ? "COPY TEST FAILED (%d)\n" : "COPY TEST PASS (%d failures, %d checks)\n", fails, checks);
  return fails != 0;
}
