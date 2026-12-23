// Whole-model co-simulation (x86 host).
//
// REF build (-DCOSIM_REF): stock TFLM kernels, writes the output tensor of
//   every operator to ref_<case>.bin.
// DUT build: firmware kernels + aaml_fuse.cc + npu_fc.h, custom instructions
//   executed by the Verilated NPU.v (its AXI port reads and writes this
//   process' memory directly) or, for matrix products outside the selected
//   operator range, by a C++ model. Every operator output that the firmware
//   materialises is compared with the reference dump.
//
//   cosim <dir> <case> [rtl_first rtl_last]
// NOFUSE=1 disables the graph fusion (tests the NPU calls in the kernels).
// case 0-4: public tests, >= 5: random ids / mask length (seed = case)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <deque>
#include <string>
#include <vector>

#include "model_data.h"
#include "public_testbench.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#ifndef COSIM_REF
#include "VNPU.h"
#include "aaml_fuse.h"
#include "npu_fc.h"
#include "tflm_ops.h"
#include "verilated.h"
#endif

extern "C" void DebugLog(const char* s) { fputs(s, stderr); }

alignas(4096) static uint8_t arena[24000000];
static FILE* g_f;
static int g_op = 0, g_bad = 0, g_cmp = 0;
static int g_lo = 0, g_hi = 100000;

#ifndef COSIM_REF
extern char __executable_start, _end;
double sc_time_stamp() { return 0; }
static VNPU* t;
static uint64_t cyc = 0, g_npu_cycles = 0;
static uint32_t rs = 12345;
static bool g_ideal = false;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
struct Burst { uint32_t addr, len, beat; uint64_t t; };
static std::deque<Burst> arq, awq;
static int b_cnt = 0;
static uint64_t done_pulses = 0;
static uint32_t last_out = 0;
static void fail(const char* m) {
  printf("ERROR @%llu op %d: %s\n", (unsigned long long)cyc, g_op, m);
  exit(1);
}
static uint32_t& M(uint32_t a) {
  if (a < (uintptr_t)&__executable_start || a >= (uintptr_t)&_end) fail("AXI address outside the image");
  return *(uint32_t*)(uintptr_t)a;
}
static void drive() {
  const bool i = g_ideal;
  t->M_AXI_ARREADY = i || (rnd() & 3);
  bool rv = !arq.empty() && cyc >= arq.front().t && (i || rnd() % 5);
  t->M_AXI_RVALID = rv;
  t->M_AXI_RDATA = rv ? M(arq.front().addr + 4 * arq.front().beat) : 0xDEADBEEF;
  t->M_AXI_RLAST = rv && arq.front().beat == arq.front().len;
  t->M_AXI_AWREADY = i || (rnd() & 1);
  t->M_AXI_WREADY = !awq.empty() && (i || (rnd() & 3));
  t->M_AXI_BVALID = b_cnt > 0;
}
static void tick() {
  // second half of the cycle: clk low, clk2x pulses once more
  t->clk = 0; t->clk2x_sim = 1; t->eval(); t->clk2x_sim = 0; t->eval();
  bool ar = t->M_AXI_ARVALID && t->M_AXI_ARREADY, r = t->M_AXI_RVALID && t->M_AXI_RREADY;
  bool aw = t->M_AXI_AWVALID && t->M_AXI_AWREADY, w = t->M_AXI_WVALID && t->M_AXI_WREADY;
  bool b = t->M_AXI_BVALID && t->M_AXI_BREADY;
  uint32_t ara = t->M_AXI_ARADDR, arl = t->M_AXI_ARLEN, awa = t->M_AXI_AWADDR, awl = t->M_AXI_AWLEN;
  uint32_t wd = t->M_AXI_WDATA, ws = t->M_AXI_WSTRB; bool wl = t->M_AXI_WLAST;
  if (t->M_AXI_ARVALID && ((ara & 3) || (ara & 0xFFF) + 4 * (arl + 1) > 0x1000)) fail("bad AR");
  if (t->M_AXI_AWVALID && ((awa & 3) || (awa & 0xFFF) + 4 * (awl + 1) > 0x1000)) fail("bad AW");
  if (t->NPU_done) { ++done_pulses; last_out = t->NPU_out; }
  t->clk = 1; t->clk2x_sim = 1; t->eval(); t->clk2x_sim = 0; t->eval();
  ++cyc;
  if (r) { Burst& f = arq.front(); if (f.beat == f.len) arq.pop_front(); else ++f.beat; }
  if (ar) arq.push_back({ara, arl, 0, cyc + (g_ideal ? 22 : 10 + (rnd() & 31))});
  if (b) --b_cnt;
  if (w) {
    Burst& f = awq.front();
    uint32_t bm = 0;
    for (int i = 0; i < 4; ++i) if (ws & (1u << i)) bm |= 0xFFu << (8 * i);
    uint32_t& d = M(f.addr + 4 * f.beat);
    d = (d & ~bm) | (wd & bm);
    if ((f.beat == f.len) != wl) fail("WLAST");
    if (wl) { awq.pop_front(); ++b_cnt; } else ++f.beat;
  }
  if (aw) awq.push_back({awa, awl, 0, 0});
  if (arq.size() > 2) fail("more than 2 outstanding reads");
  if (awq.size() + (size_t)b_cnt > 2) fail("more than 2 outstanding writes");
  drive();
}
static uint32_t rtl_cmd(int f3, int f7, uint32_t a, uint32_t b) {
  t->funct3_i = f3; t->funct7_i = f7; t->rs1_i = a; t->rs2_i = b; t->NPU_start = 1;
  uint64_t n = done_pulses, c0 = cyc;
  tick(); t->NPU_start = 0;
  while (done_pulses == n) { tick(); if (cyc - c0 > 50000000) fail("timeout"); }
  tick(); tick();
  return last_out;
}
static uint32_t c[64];
static void model_mm() {
  static int8_t X[128 * 2048];
  const int m = c[4], k = c[5], n = c[6];
  if (!(c[15] & 1)) memcpy(X, (void*)(uintptr_t)c[0], m * k);
  const int8_t* W = (int8_t*)(uintptr_t)c[1];
  const int32_t* B = (int32_t*)(uintptr_t)c[2];
  int8_t* Y = (int8_t*)(uintptr_t)c[3];
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      int32_t a = c[13] ? B[j] : 0;
      const int8_t *x = X + i * k, *w = W + j * k;
      const int32_t xo = c[7], wo = c[14];
      for (int q = 0; q < k; ++q) a += (x[q] + xo) * (w[q] + wo);
      int32_t o = tflite::MultiplyByQuantizedMultiplier(a, (int32_t)c[9], (int)c[10]) + (int32_t)c[8];
      o = std::min((int32_t)c[12], std::max((int32_t)c[11], o));
      if (c[15] & 2) Y[(j >> 6) * c[45] + (j & 63) * c[44] + i] = o;
      else Y[(j >> 6) * c[45] + i * c[44] + (j & 63)] = o;
    }
}
static bool g_model_run = false, g_last_model = false;
extern "C" uint32_t npu_host_insn(int f3, int f7, uint32_t a, uint32_t b) {
  if (f3 == 3) { c[f7 & 63] = a; c[(f7 + 1) & 63] = b; return rtl_cmd(f3, f7, a, b); }
  const bool rtl = g_op >= g_lo && g_op <= g_hi;
  if (f3 == 4) {
    if (!rtl) { model_mm(); g_model_run = g_last_model = true; return 0; }
    if ((c[15] & 1) && g_last_model) fail("keep_x after a modelled run");
    g_last_model = false;
  }
  if (f3 == 5 && g_model_run) { g_model_run = false; return 0; }
  uint32_t r = rtl_cmd(f3, f7, a, b);
  if (f3 == 5) { g_npu_cycles += r; if (getenv("V")) printf("  op %d run %u cycles\n", g_op, r); }
  return r;
}
using R = ProjectOpResolver;
#else
using R = tflite::MicroMutableOpResolver<24>;
#endif

static const TfLiteRegistration* g_reg[160];
template <int K> struct W {
  static TfLiteStatus Eval(TfLiteContext* ctx, TfLiteNode* node) {
    TfLiteStatus s = g_reg[K]->invoke(ctx, node);
    const TfLiteEvalTensor* o = ctx->GetEvalTensor(ctx, node->outputs->data[0]);
    size_t sz = 1;
    for (int i = 0; i < o->dims->size; ++i) sz *= o->dims->data[i];
    sz *= o->type == kTfLiteInt8 || o->type == kTfLiteBool ? 1 : 4;
#ifdef COSIM_REF
    uint32_t h = (uint32_t)sz;
    fwrite(&h, 4, 1, g_f); fwrite(o->data.raw, 1, sz, g_f);
#else
    uint32_t h = 0;
    if (fread(&h, 4, 1, g_f) != 1 || h != sz) { printf("ref dump out of step at op %d\n", g_op); exit(1); }
    std::vector<int8_t> ref(sz);
    if (fread(ref.data(), 1, sz, g_f) != sz) exit(1);
    if (aaml_op_materialised(node)) {
      ++g_cmp;
      size_t bad = 0, first = 0;
      for (size_t i = 0; i < sz; ++i)
        if (ref[i] != ((int8_t*)o->data.raw)[i] && !bad++) first = i;
      if (bad) {
        printf("MISMATCH op %d builtin %d: %zu / %zu bytes, first %zu got %d want %d\n", g_op, K, bad, sz,
               first, ((int8_t*)o->data.raw)[first], ref[first]);
        ++g_bad;
        memcpy(o->data.raw, ref.data(), sz);   // continue from good data
      }
    }
#endif
    ++g_op;
    return s;
  }
};
typedef TfLiteStatus (*EvalFn)(TfLiteContext*, TfLiteNode*);
template <int K> struct Fill { static void f(EvalFn* t) { t[K] = W<K>::Eval; Fill<K - 1>::f(t); } };
template <> struct Fill<-1> { static void f(EvalFn*) {} };

class Tap : public tflite::MicroOpResolver {
 public:
  explicit Tap(R* r) : r_(r) {
    EvalFn ev[160];
    Fill<159>::f(ev);
    for (int i = 0; i < 160; ++i) {
      g_reg[i] = r->FindOp((tflite::BuiltinOperator)i);
      if (g_reg[i]) { reg_[i] = *g_reg[i]; reg_[i].invoke = ev[i]; }
    }
  }
  const TfLiteRegistration* FindOp(tflite::BuiltinOperator op) const override { return g_reg[op] ? &reg_[op] : nullptr; }
  const TfLiteRegistration* FindOp(const char*) const override { return nullptr; }
  tflite::TfLiteBridgeBuiltinParseFunction GetOpDataParser(tflite::BuiltinOperator op) const override { return r_->GetOpDataParser(op); }
  void operator delete(void*) {}
 private:
  R* r_;
  TfLiteRegistration reg_[160];
};

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string dir = argv[1];
  const int cs = atoi(argv[2]);
  if (argc > 4) { g_lo = atoi(argv[3]); g_hi = atoi(argv[4]); }
  static R r;
#ifdef COSIM_REF
  r.AddAdd(); r.AddBatchMatMul(); r.AddCast(); r.AddDequantize(); r.AddFullyConnected(); r.AddGather();
  r.AddMean(); r.AddMul(); r.AddQuantize(); r.AddReshape(); r.AddRsqrt(); r.AddSoftmax();
  r.AddSquaredDifference(); r.AddStridedSlice(); r.AddSub(); r.AddTanh(); r.AddTranspose();
#else
  g_ideal = getenv("IDEAL") != nullptr;
  t = new VNPU; t->rst_n = 0; t->NPU_start = 0; drive();
  for (int i = 0; i < 5; ++i) tick();
  t->rst_n = 1; tick();
  tflm_register_project_ops(&r);
#endif
  static Tap tap(&r);
  static tflite::MicroInterpreter in(tflite::GetModel(g_model), tap, arena, sizeof(arena));
  if (in.AllocateTensors() != kTfLiteOk) { puts("alloc failed"); return 1; }
#ifndef COSIM_REF
  g_aaml_fuse_enable = getenv("NOFUSE") == nullptr;   // NOFUSE: kernel-level NPU calls only
  aaml_fuse_finalize();
  printf("fused: ln %u att %u fc %u\n", g_aaml_fused_ln, g_aaml_fused_att, g_aaml_fused_fc);
#endif
  g_f = fopen((dir + "/ref_" + argv[2] + ".bin").c_str(),
#ifdef COSIM_REF
              "wb");
#else
              "rb");
#endif
  if (!g_f) { puts("no dump file"); return 1; }
  int32_t ids[125], mask[125];
  if (cs < 5) { memcpy(ids, public_input_ids[cs], 500); memcpy(mask, public_attention_mask[cs], 500); }
  else {
    srand(cs);
    const int len = 1 + rand() % 125;
    for (int i = 0; i < 125; ++i) { mask[i] = i < len; ids[i] = i < len ? rand() % 30522 : 0; }
  }
  // same order as the firmware's profile: input 0 = mask, input 1 = ids
  // unless the tensor names say otherwise
  for (int i = 0; i < 2; ++i) {
    TfLiteTensor* x = in.input(i);
    memcpy(x->data.i32, i == 1 ? ids : mask, 500);
  }
  if (in.Invoke() != kTfLiteOk) { puts("invoke failed"); return 1; }
  const float* o = in.output(0)->data.f;
  printf("case %d out %.6f %.6f", cs, o[0], o[1]);
  if (cs < 5) printf("  golden %.6f %.6f", public_golden_output[cs][0], public_golden_output[cs][1]);
  puts("");
  fflush(g_f);
#ifndef COSIM_REF
  printf("%s: %d operator outputs compared, %d mismatching, NPU (RTL) cycles %llu\n",
         g_bad ? "FAIL" : "PASS", g_cmp, g_bad, (unsigned long long)g_npu_cycles);
  exit(g_bad != 0);
#endif
  exit(0);
}
