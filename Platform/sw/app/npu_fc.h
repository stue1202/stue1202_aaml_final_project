#ifndef PLATFORM_SW_APP_NPU_FC_H_
#define PLATFORM_SW_APP_NPU_FC_H_

// Driver for the int8 matrix-multiply NPU (hw/srcs/NPU.v).
//
//   Y[m][n] = clamp(MBQM(sum_k (X[m][k]+in_off)*(W[n][k]+w_off) + B[n],
//                        mult, shift) + out_off, act_min, act_max)
//
// X: M x K, W: N x K, Y: M x N (row-major int8), B: N int32. Callers fall back
// to the TFLM reference loop when npu_mm_supported() / npu_mm_aligned() fail.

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
// Host tests: the custom instructions are executed by npu_host_insn(), which
// is either a C++ model or the Verilated RTL (see hw/sim/cosim).
#define NPU_FC_AVAILABLE 1
#define NPU_FC_HOST 1
#else
#define NPU_FC_AVAILABLE 0
#endif

// K and the row stride (= N unless M = 1) must be multiples of 4, and so must
// all operand addresses (npu_mm_aligned).
static inline bool npu_mm_supported(int m, int k, int n) {
  return NPU_FC_AVAILABLE && m >= 1 && m <= 128 && k >= 4 && k <= 2048 &&
         n >= 1 && n <= 2048 && (k & 3) == 0 && ((n & 3) == 0 || m == 1);
}
static inline bool npu_mm_aligned(const void* x, const void* w, const void* b,
                                  const void* y) {
  return (((uintptr_t)x | (uintptr_t)w | (uintptr_t)b | (uintptr_t)y) & 3) == 0;
}

extern uint32_t g_npu_use_fence;     // fence.i before each launch (default 1)
extern uint32_t g_npu_busy_total;    // sum of NPU WAIT cycle counts
extern uint32_t g_npu_cache_total;   // CPU cycles spent in cache maintenance
extern uint32_t g_npu_fc_calls;
extern uint32_t g_npu_fc_last_cycles;
extern uint32_t g_aaml_dbg[8];       // ad-hoc profiling counters

#if defined(NPU_FC_HOST)

extern "C" uint32_t npu_host_insn(int f3, int f7, uint32_t a, uint32_t b);
#define NPU_FC_INSN(f3, f7, a, b) \
  npu_host_insn((f3), (f7), (uint32_t)(a), (uint32_t)(b))
static inline uint32_t npu_rdcycle() { return 0; }
static inline void npu_clean_lines(const void*, uint32_t) {}
static inline void npu_flush_lines(const void*, uint32_t) {}
static inline void npu_fence() {}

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

static inline uint32_t npu_rdcycle() {
  uint32_t c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c;
}

// Write dirty lines of a range back to DDR (lines stay valid).
static inline void npu_clean_lines(const void* p, uint32_t n) {
  const uint32_t t0 = npu_rdcycle();
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31u;
  const uintptr_t e = (uintptr_t)p + n;
  for (; a < e; a += 32) {
    register uintptr_t a0 asm("a0") = a;
    __asm__ volatile(".word 0x0015200F" : "+r"(a0) : : "memory");  // cbo.clean
  }
  g_npu_cache_total += npu_rdcycle() - t0;
}

// Write back and drop lines (NPU-written data the CPU is about to read, or
// lines the NPU is about to overwrite).
static inline void npu_flush_lines(const void* p, uint32_t n) {
  const uint32_t t0 = npu_rdcycle();
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31u;
  const uintptr_t e = (uintptr_t)p + n;
  for (; a < e; a += 32) {
    register uintptr_t a0 asm("a0") = a;
    __asm__ volatile(".word 0x0025200F" : "+r"(a0) : : "memory");  // cbo.flush
  }
  g_npu_cache_total += npu_rdcycle() - t0;
}

// fence.i makes the D-cache write back every dirty line (dcache_pro.v
// clean_all walk), so the NPU sees everything the CPU wrote.
static inline void npu_fence() {
  const uint32_t t0 = npu_rdcycle();
  __asm__ volatile("fence.i" : : : "memory");
  g_npu_cache_total += npu_rdcycle() - t0;
}

#else  // !NPU_FC_AVAILABLE

#define NPU_FC_INSN(f3, f7, a, b) ((void)(a), (void)(b), 0u)
static inline void npu_clean_lines(const void*, uint32_t) {}
static inline void npu_flush_lines(const void*, uint32_t) {}
static inline void npu_fence() {}

#endif  // NPU_FC_AVAILABLE

#define NPU_ADDR(p) ((uint32_t)(uintptr_t)(p))

static inline void npu_pre_launch() {
  if (g_npu_use_fence) npu_fence();
}
// With g_npu_use_fence every launch starts with a fence, which makes the
// per-line clean redundant.
static inline void npu_cbo_clean_range(const void* p, uint32_t n) {
  if (!g_npu_use_fence) npu_clean_lines(p, n);
}
static inline void npu_cbo_flush_range(const void* p, uint32_t n) {
  npu_flush_lines(p, n);
}

static inline void npu_wait() {
  g_npu_fc_last_cycles = NPU_FC_INSN(5, 0, 0, 0);
  g_npu_busy_total += g_npu_fc_last_cycles;
}

// ---------------------------------------------------------------------------
// Matrix-multiply array
// ---------------------------------------------------------------------------
// Shape, quantisation and output layout shared by all launches that follow.
//   keep_x : reuse the X operand of the previous run
//   trn    : each 64-column tile is written transposed (64 rows of M bytes)
//   zero   : kMmRecord  = remember which output columns are zero in all M rows
//            kMmSkip    = X is the output of the last recording run (same M,
//                         K = its N, w_off = 0): leave its zero columns out
//   rstride: bytes between output rows (0 = N), tstride: bytes between tiles
enum { kMmRecord = 4, kMmSkip = 8, kMmGather = 16 };
static inline void npu_mm_config(int m, int k, int n, int32_t in_off,
                                 int32_t w_off, int32_t out_off, int32_t mult,
                                 int shift, int32_t act_min, int32_t act_max,
                                 bool has_bias, bool keep_x = false,
                                 bool trn = false, int rstride = 0,
                                 int tstride = 64, int zero = 0) {
  NPU_FC_INSN(3, 4, m, k);
  NPU_FC_INSN(3, 6, n, in_off);
  NPU_FC_INSN(3, 8, out_off, mult);
  NPU_FC_INSN(3, 10, shift, act_min);
  NPU_FC_INSN(3, 12, act_max, has_bias ? 1 : 0);
  NPU_FC_INSN(3, 14, w_off, (keep_x ? 1 : 0) | (trn ? 2 : 0) | zero);
  NPU_FC_INSN(3, 44, rstride ? rstride : n, tstride);
}

// kMmGather: address of the second copy of W, grouped by input column.
static inline void npu_mm_grouped(const int8_t* wg) { NPU_FC_INSN(3, 46, NPU_ADDR(wg), 0); }

// Starts one product (no cache maintenance, returns immediately).
static inline void npu_mm_start(const int8_t* x, const int8_t* w,
                                const int32_t* bias, int8_t* y) {
  NPU_FC_INSN(3, 0, NPU_ADDR(x), NPU_ADDR(w));
  NPU_FC_INSN(3, 2, NPU_ADDR(bias), NPU_ADDR(y));
  NPU_FC_INSN(4, 0, 0, 0);
  ++g_npu_fc_calls;
}

// One product with the current configuration (blocking).
static inline void npu_mm_launch(const int8_t* x, const int8_t* w,
                                 const int32_t* bias, int8_t* y) {
  npu_pre_launch();
  npu_mm_start(x, w, bias, y);
  npu_wait();
}

// FullyConnected: W and bias are read-only model data (already in DDR).
static inline bool npu_fc_run(const int8_t* x, const int8_t* w,
                              const int32_t* bias, int8_t* y, int m, int k,
                              int n, int32_t input_offset,
                              int32_t filter_offset, int32_t output_offset,
                              int32_t output_multiplier, int output_shift,
                              int32_t act_min, int32_t act_max) {
  if (!npu_mm_supported(m, k, n)) return false;
  if (!npu_mm_aligned(x, w, bias, y)) return false;
  npu_cbo_clean_range(x, (uint32_t)(m * k));
  npu_cbo_flush_range(y, (uint32_t)(m * n));
  npu_mm_config(m, k, n, input_offset, filter_offset, output_offset,
                output_multiplier, output_shift, act_min, act_max,
                bias != nullptr);
  npu_mm_launch(x, w, bias, y);
  return true;
}

// ---------------------------------------------------------------------------
// Fused units (blocking, no cache maintenance; see hw/srcs/ln_unit.v and
// sm_unit.v for the parameter blocks)
// ---------------------------------------------------------------------------
static inline void npu_unit_cfg(const void* a, const void* b, void* y,
                                const uint32_t* p, int rows, int cols) {
  NPU_FC_INSN(3, 16, NPU_ADDR(a), NPU_ADDR(b));
  NPU_FC_INSN(3, 18, NPU_ADDR(y), NPU_ADDR(p));
  NPU_FC_INSN(3, 20, rows, cols);
}
static inline void npu_ln_run(const int8_t* a, const int8_t* b, int8_t* y,
                              const uint32_t* p, int rows, int cols, int rep = 0) {
  npu_unit_cfg(a, b, y, p, rows, cols | (rep << 16));   // rep bit 0 / 1: a / b is one row
  NPU_FC_INSN(6, 0, 0, 0);
  npu_wait();
}
static inline void npu_sm_run(const int8_t* s, int8_t* y, const uint32_t* p,
                              int rows, int cols) {
  npu_unit_cfg(s, s, y, p, rows, cols);
  NPU_FC_INSN(6, 1, 0, 0);
  npu_wait();
}

// Strided word copy on the copy unit (hw/srcs/cp_unit.v), blocking, no cache
// maintenance (see npu_copy3d).
static inline void npu_cp_run(const void* src, void* dst, int words, int rows,
                              int planes, int32_t ss, int32_t ds, int32_t sp,
                              int32_t dp) {
  NPU_FC_INSN(3, 34, NPU_ADDR(src), NPU_ADDR(dst));
  NPU_FC_INSN(3, 36, words, rows);
  NPU_FC_INSN(3, 38, planes, ss);
  NPU_FC_INSN(3, 40, ds, sp);
  NPU_FC_INSN(3, 42, dp, 0);
  NPU_FC_INSN(7, 0, 0, 0);
  npu_wait();
}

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
  npu_pre_launch();
  npu_cp_run(src, dst, words, rows, planes, ss, ds, sp, dp);
  return true;
}

#endif  // PLATFORM_SW_APP_NPU_FC_H_
