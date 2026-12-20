#ifndef PLATFORM_SW_APP_NPU_FC_H_
#define PLATFORM_SW_APP_NPU_FC_H_

// Driver for the int8 matrix-multiply NPU (hw/srcs/NPU.v).
//
//   Y[m][n] = clamp(MBQM(sum_k (X[m][k]+in_off)*(W[n][k]+w_off) + B[n],
//                        mult, shift) + out_off, act_min, act_max)
//
// X: M x K, W: N x K, Y: M x N (row-major int8, any alignment), B: N int32.
// Callers fall back to the TFLM reference loop when npu_mm_supported() fails.

#include <stdint.h>

#include "npu_debug_config.h"

#if AAML_NPU_VERIFY
#include <stdio.h>
#include <string.h>
extern int8_t g_aaml_vbuf[262144];
extern uint32_t g_aaml_vchecks, g_aaml_vfails;
// bit per op type: 0 bmm, 1 add, 2 mul, 3 sub, 4 sqdiff, 5 rowsum, 6 fc
extern uint32_t g_aaml_vmask;
static inline bool aaml_von(int bit) { return (g_aaml_vmask >> bit) & 1u; }
// save the NPU result before the reference code overwrites the output
static inline void aaml_vsave(const void* out, uint32_t n) {
  if (n <= sizeof(g_aaml_vbuf)) memcpy(g_aaml_vbuf, out, n);
}
static inline void aaml_vcheck(const char* name, const void* ref, uint32_t n,
                               int a, int b, int c) {
  if (n > sizeof(g_aaml_vbuf)) return;
  const int8_t* r = (const int8_t*)ref;
  uint32_t bad = 0, first = 0;
  for (uint32_t i = 0; i < n; ++i)
    if (g_aaml_vbuf[i] != r[i]) { if (!bad) first = i; ++bad; }
  ++g_aaml_vchecks;
  if (bad) {
    ++g_aaml_vfails;
    printf("VERIFY %s (%d,%d,%d): %u/%u bytes differ, first @%u npu=%d ref=%d\n",
           name, a, b, c, (unsigned)bad, (unsigned)n, (unsigned)first,
           g_aaml_vbuf[first], r[first]);
  }
}
#else
static inline bool aaml_von(int) { return false; }
static inline void aaml_vsave(const void*, uint32_t) {}
static inline void aaml_vcheck(const char*, const void*, uint32_t, int, int, int) {}
#endif

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
#define NPU_FC_AVAILABLE 1
#elif defined(NPU_HOST_MODEL)
// Host tests: the NPU is replaced by a C++ model of its documented behaviour
// (see sw/host_tests), so the kernel-side operand mapping can be checked.
#define NPU_FC_AVAILABLE 1
#define NPU_FC_HOST 1
#else
#define NPU_FC_AVAILABLE 0
#endif

enum NpuEwOp { kNpuEwAdd = 0, kNpuEwSub = 1, kNpuEwMul = 2, kNpuEwSqd = 3,
               kNpuEwRowSum = 4, kNpuEwSm1 = 5, kNpuEwSm2 = 6 };
enum NpuEwMode { kNpuEwFull = 0, kNpuEwRow = 1, kNpuEwCol = 2,
                 kNpuEwScalar = 3 };

struct NpuEwQuant {
  int32_t o1, o2, ls, m1, sh1, m2, sh2, mo, sho, oo, amin, amax;
};

static inline bool npu_mm_supported(int m, int k, int n) {
  return NPU_FC_AVAILABLE && m >= 1 && m <= 128 && k >= 1 && k <= 2048 &&
         n >= 1 && n <= 2048;
}

#if defined(NPU_FC_HOST)

static inline void npu_cbo_clean_range(const void*, uint32_t) {}
static inline void npu_cbo_flush_range(const void*, uint32_t) {}
void npu_host_mm_config(int m, int k, int n, int32_t in_off, int32_t w_off,
                        int32_t out_off, int32_t mult, int shift,
                        int32_t act_min, int32_t act_max, bool has_bias);
void npu_host_mm_launch(const int8_t* x, const int8_t* w, const int32_t* bias,
                        int8_t* y);
void npu_host_ew_run(int op, const void* a, int mode_a, const void* b,
                     int mode_b, void* y, int rows, int cols,
                     const NpuEwQuant& q, int ystride, bool a_trn);
static inline void npu_mm_config(int m, int k, int n, int32_t in_off,
                                 int32_t w_off, int32_t out_off, int32_t mult,
                                 int shift, int32_t act_min, int32_t act_max,
                                 bool has_bias) {
  npu_host_mm_config(m, k, n, in_off, w_off, out_off, mult, shift, act_min,
                     act_max, has_bias);
}
static inline void npu_mm_launch(const int8_t* x, const int8_t* w,
                                 const int32_t* bias, int8_t* y) {
  npu_host_mm_launch(x, w, bias, y);
}
static inline bool npu_fc_run(const int8_t* x, const int8_t* w,
                              const int32_t* bias, int8_t* y, int m, int k,
                              int n, int32_t input_offset,
                              int32_t filter_offset, int32_t output_offset,
                              int32_t output_multiplier, int output_shift,
                              int32_t act_min, int32_t act_max) {
  if (!npu_mm_supported(m, k, n)) return false;
  npu_mm_config(m, k, n, input_offset, filter_offset, output_offset,
                output_multiplier, output_shift, act_min, act_max,
                bias != nullptr);
  npu_mm_launch(x, w, bias, y);
  return true;
}
static inline void npu_ew_run(int op, const void* a, int mode_a, const void* b,
                              int mode_b, void* y, int rows, int cols,
                              const NpuEwQuant& q, int ystride = 0,
                              bool a_trn = false) {
  npu_host_ew_run(op, a, mode_a, b, mode_b, y, rows, cols, q, ystride, a_trn);
}
// copy unit model: for p, r: copy `words` words (byte strides)
static inline void npu_cp_run(const void* src, void* dst, int words, int rows,
                              int planes, int32_t ss, int32_t ds, int32_t sp,
                              int32_t dp) {
  for (int p = 0; p < planes; ++p)
    for (int r = 0; r < rows; ++r) {
      const uint8_t* s = (const uint8_t*)src + (intptr_t)p * sp + (intptr_t)r * ss;
      uint8_t* d = (uint8_t*)dst + (intptr_t)p * dp + (intptr_t)r * ds;
      for (int i = 0; i < words * 4; ++i) d[i] = s[i];
    }
}

#elif NPU_FC_AVAILABLE

#define NPU_FC_INSN(f3, f7, a, b)                                          \
  ({                                                                       \
    uint32_t npu_r_;                                                       \
    __asm__ volatile(".insn r 0x0B, " #f3 ", " #f7 ", %0, %1, %2"          \
                     : "=r"(npu_r_)                                        \
                     : "r"((uint32_t)(a)), "r"((uint32_t)(b))              \
                     : "memory");                                          \
    npu_r_;                                                                \
  })

extern uint32_t g_npu_use_fence;
extern uint32_t g_npu_busy_total;    // sum of NPU WAIT cycle counts
extern uint32_t g_npu_cache_total;   // CPU cycles spent in cache maintenance
extern uint32_t g_aaml_dbg[8];       // ad-hoc profiling counters
static inline uint32_t npu_rdcycle() {
  uint32_t c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c;
}

// Write dirty lines back so the NPU reads what the CPU produced. With
// g_npu_use_fence set, every launch starts with fence.i, which makes the
// D-cache write back every dirty line (dcache_pro.v clean_all walk), so the
// per-line clean is redundant and skipped.
static inline void npu_cbo_clean_range(const void* p, uint32_t n) {
  if (g_npu_use_fence) return;
  const uint32_t t0 = npu_rdcycle();
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31u;
  const uintptr_t e = (uintptr_t)p + n;
  for (; a < e; a += 32) {
    register uintptr_t a0 asm("a0") = a;
    __asm__ volatile(".word 0x0015200F" : "+r"(a0) : : "memory");  // cbo.clean
  }
  g_npu_cache_total += npu_rdcycle() - t0;
}

// Write back and drop lines the NPU is about to overwrite.
static inline void npu_cbo_flush_range(const void* p, uint32_t n) {
  const uint32_t t0 = npu_rdcycle();
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31u;
  const uintptr_t e = (uintptr_t)p + n;
  for (; a < e; a += 32) {
    register uintptr_t a0 asm("a0") = a;
    __asm__ volatile(".word 0x0025200F" : "+r"(a0) : : "memory");  // cbo.flush
  }
  g_npu_cache_total += npu_rdcycle() - t0;
}

// Issued right before every START: fence.i writes back all dirty D-cache
// lines, so the NPU sees everything the CPU wrote (replaces per-line cleans).
static inline void npu_pre_launch() {
  if (g_npu_use_fence) {
    const uint32_t t0 = npu_rdcycle();
    __asm__ volatile("fence.i" : : : "memory");
    g_npu_cache_total += npu_rdcycle() - t0;
  }
}

extern uint32_t g_npu_fc_calls;
extern uint32_t g_npu_ew_calls;
extern uint32_t g_npu_use_fence;   // fence.i before each launch (default 1)
extern uint32_t g_npu_fc_last_cycles;

// Shape and quantisation parameters shared by all launches that follow.
static inline void npu_mm_config(int m, int k, int n, int32_t in_off,
                                 int32_t w_off, int32_t out_off, int32_t mult,
                                 int shift, int32_t act_min, int32_t act_max,
                                 bool has_bias) {
  NPU_FC_INSN(3, 4, m, k);
  NPU_FC_INSN(3, 6, n, in_off);
  NPU_FC_INSN(3, 8, out_off, mult);
  NPU_FC_INSN(3, 10, shift, act_min);
  NPU_FC_INSN(3, 12, act_max, has_bias ? 1 : 0);
  NPU_FC_INSN(3, 14, w_off, 0);
}

// One matrix product with the current configuration (blocking).
static inline void npu_mm_launch(const int8_t* x, const int8_t* w,
                                 const int32_t* bias, int8_t* y) {
  NPU_FC_INSN(3, 0, x, w);
  NPU_FC_INSN(3, 2, bias, y);
  npu_pre_launch();
  NPU_FC_INSN(4, 0, 0, 0);                        // START
  g_npu_fc_last_cycles = NPU_FC_INSN(5, 0, 0, 0);  // WAIT
  g_npu_busy_total += g_npu_fc_last_cycles;
  ++g_npu_fc_calls;
}

// FullyConnected: W and bias are read-only model data (already in DDR).
static inline bool npu_fc_run(const int8_t* x, const int8_t* w,
                              const int32_t* bias, int8_t* y, int m, int k,
                              int n, int32_t input_offset,
                              int32_t filter_offset, int32_t output_offset,
                              int32_t output_multiplier, int output_shift,
                              int32_t act_min, int32_t act_max) {
  if (!npu_mm_supported(m, k, n)) return false;
  if (bias && ((uintptr_t)bias & 3)) return false;
  npu_cbo_clean_range(x, (uint32_t)(m * k));
  npu_cbo_flush_range(y, (uint32_t)(m * n));
  npu_mm_config(m, k, n, input_offset, filter_offset, output_offset,
                output_multiplier, output_shift, act_min, act_max,
                bias != nullptr);
  npu_mm_launch(x, w, bias, y);
  return true;
}

// ---------------------------------------------------------------------------
// Elementwise / row-sum unit (hw/srcs/ew_unit.v)
// ---------------------------------------------------------------------------

// Runs one elementwise op over an R x D output (blocking). The caller is
// responsible for cache maintenance of the operand / output ranges.
// ystride: output row stride in bytes (0 = cols). a_trn: A is a preloaded
// block of D rows of R bytes read transposed (element (r, c) = A[c*R + r]).
static inline void npu_ew_run(int op, const void* a, int mode_a, const void* b,
                              int mode_b, void* y, int rows, int cols,
                              const NpuEwQuant& q, int ystride = 0,
                              bool a_trn = false) {
  NPU_FC_INSN(3, 16, a, b);
  NPU_FC_INSN(3, 18, y, rows);
  NPU_FC_INSN(3, 20, cols,
              op | (mode_a << 4) | (mode_b << 8) | (a_trn ? 8 : 0));
  NPU_FC_INSN(3, 43, ystride, 0);
  NPU_FC_INSN(3, 22, q.o1, q.o2);
  NPU_FC_INSN(3, 24, q.ls, q.m1);
  NPU_FC_INSN(3, 26, q.sh1, q.m2);
  NPU_FC_INSN(3, 28, q.sh2, q.mo);
  NPU_FC_INSN(3, 30, q.sho, q.oo);
  NPU_FC_INSN(3, 32, q.amin, q.amax);
  npu_pre_launch();
  NPU_FC_INSN(6, 0, 0, 0);                         // EW_START
  g_npu_fc_last_cycles = NPU_FC_INSN(5, 0, 0, 0);  // WAIT
  g_npu_busy_total += g_npu_fc_last_cycles;
  ++g_npu_ew_calls;
}

// Strided word copy on the copy unit (hw/srcs/cp_unit.v), blocking. The caller
// is responsible for cache maintenance (see npu_copy3d).
static inline void npu_cp_run(const void* src, void* dst, int words, int rows,
                              int planes, int32_t ss, int32_t ds, int32_t sp,
                              int32_t dp) {
  NPU_FC_INSN(3, 34, src, dst);
  NPU_FC_INSN(3, 36, words, rows);
  NPU_FC_INSN(3, 38, planes, ss);
  NPU_FC_INSN(3, 40, ds, sp);
  NPU_FC_INSN(3, 42, dp, 0);
  npu_pre_launch();
  NPU_FC_INSN(7, 0, 0, 0);                         // CP_START
  g_npu_fc_last_cycles = NPU_FC_INSN(5, 0, 0, 0);  // WAIT
  g_npu_busy_total += g_npu_fc_last_cycles;
}

#else  // !NPU_FC_AVAILABLE

static inline void npu_cbo_clean_range(const void*, uint32_t) {}
static inline void npu_cbo_flush_range(const void*, uint32_t) {}
static inline void npu_mm_config(int, int, int, int32_t, int32_t, int32_t,
                                 int32_t, int, int32_t, int32_t, bool) {}
static inline void npu_mm_launch(const int8_t*, const int8_t*, const int32_t*,
                                 int8_t*) {}
static inline bool npu_fc_run(const int8_t*, const int8_t*, const int32_t*,
                              int8_t*, int, int, int, int32_t, int32_t,
                              int32_t, int32_t, int, int32_t, int32_t) {
  return false;
}
static inline void npu_ew_run(int, const void*, int, const void*, int, void*,
                              int, int, const NpuEwQuant&, int = 0,
                              bool = false) {}
static inline void npu_cp_run(const void*, void*, int, int, int, int32_t,
                              int32_t, int32_t, int32_t) {}

#endif  // NPU_FC_AVAILABLE

// 3-level strided copy with cache maintenance:
//   for p < planes, r < rows: dst[p*dp + r*ds ..] = src[p*sp + r*ss ..] (words*4 B)
// Addresses and (non-negative) byte strides must be multiples of 4, and the
// source and destination ranges must not overlap. Returns false if unsupported.
static inline bool npu_copy3d(const void* src, void* dst, int words, int rows,
                              int planes, int32_t ss, int32_t ds, int32_t sp,
                              int32_t dp) {
  if (!NPU_FC_AVAILABLE) return false;
  if (words < 1 || words > 65535 || rows < 1 || rows > 65535 || planes < 1 ||
      planes > 65535)
    return false;
  if ((((uintptr_t)src | (uintptr_t)dst | (uint32_t)ss | (uint32_t)ds |
        (uint32_t)sp | (uint32_t)dp) & 3u) != 0)
    return false;
  if (ss < 0 || ds < 0 || sp < 0 || dp < 0) return false;
  const uint32_t sspan = (uint32_t)(planes - 1) * (uint32_t)sp +
                         (uint32_t)(rows - 1) * (uint32_t)ss + (uint32_t)words * 4u;
  const uint32_t dspan = (uint32_t)(planes - 1) * (uint32_t)dp +
                         (uint32_t)(rows - 1) * (uint32_t)ds + (uint32_t)words * 4u;
  const uintptr_t s0 = (uintptr_t)src, d0 = (uintptr_t)dst;
  if (s0 < d0 + dspan && d0 < s0 + sspan) return false;   // overlap
  npu_cbo_clean_range(src, sspan);
  npu_cbo_flush_range(dst, dspan);
  npu_cp_run(src, dst, words, rows, planes, ss, ds, sp, dp);
  return true;
}

#endif  // PLATFORM_SW_APP_NPU_FC_H_
