#include "aaml_fuse.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>

#include "npu_fc.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_context.h"

uint32_t g_aaml_fused_ln = 0, g_aaml_fused_att = 0, g_aaml_fused_fc = 0;
bool g_aaml_fuse_enable = true;

namespace {

using tflite::MultiplyByQuantizedMultiplier;

// ---------------------------------------------------------------------------
// recorded graph
// ---------------------------------------------------------------------------
const int kMaxOps = 400, kMaxTensors = 640;

struct TInfo {
  float scale;
  int32_t zp;
  int32_t flat;           // number of elements
  int16_t rank;
  int16_t type;
  int32_t dims[4];
  const void* cdata;      // constant data (or nullptr)
  bool npu;               // written by a macro without touching the cache
};

enum Action { kRunKernel = 0, kNop, kRunLn, kRunAtt, kRunFc, kRunGather };

struct OpRec {
  TfLiteNode* node;
  int16_t kind;
  int16_t action;
  int16_t macro;          // index into g_ln / g_att
  int16_t in[3];
  int16_t out;
  int8_t zero;            // kMmRecord / kMmSkip / kMmGather for an FC -> FC pair
  int8_t wg;              // kMmGather: index into g_wg
  int16_t ln;             // constant-attention projection: LN macro reading it, -1 = none
  int16_t rows;           // rows needed by the graph (0 = all, 1 = [CLS] only)
};

OpRec g_ops[kMaxOps];
TInfo g_t[kMaxTensors];
int g_nops = 0;
int g_cursor = 0;
bool g_final = false;
bool g_cpu_wrote = true;  // a CPU kernel ran since the last fence
TfLiteContext* g_ctx = nullptr;
bool g_overflow = false;
TfLiteRegistration g_orig[kAamlNumOps];

// ---------------------------------------------------------------------------
// macro descriptors
// ---------------------------------------------------------------------------
const int kMaxLn = 20, kMaxAtt = 10;
const int kSeq = 128;                     // padded sequence length
const int kHeads = 8, kHead = 64, kDim = 512;

struct LnMacro {
  int a, b, y, rows, cols;
  int rep;                // this inference: 1 = only row 0 of a was written (same for all rows), 2 = b
};
struct Rq { int32_t mult; int shift; };
struct AttMacro {
  int fc[3];              // op index of K, Q, V projections
  int x, y, mask, rows;
  Rq b1, b2;
  int32_t b1_xo, b1_wo, b1_yo, b2_xo, b2_wo, b2_yo;
  int mul, add1, add2;    // op indices of the score post-processing chain
  int8_t cls_val[2];
  bool cls_const[2];      // LUT of the class has the same value for all scores
  bool cls_used[2];       // class occurs in the mask of this inference
  int proj;               // op index of the output projection, -1 = not private
  bool one_row;           // this inference: only row 0 of y was written
};
LnMacro g_ln[kMaxLn];
AttMacro g_att[kMaxAtt];
int g_nln = 0, g_natt = 0;

const int kLnWords = 3072, kSmWords = 768;
alignas(64) uint32_t g_ln_p[kMaxLn][kLnWords];
alignas(64) uint32_t g_sm_p[kMaxAtt][kSmWords];
// NPU-only scratch (never touched by the CPU)
alignas(128) int8_t g_sk[kHeads * kSeq * kHead];
alignas(128) int8_t g_sq[kHeads * kSeq * kHead];
alignas(128) int8_t g_sv[kHeads * kHead * kSeq];
alignas(128) int8_t g_ss[kHeads * kSeq * kSeq];
alignas(128) int8_t g_sa[kHeads * kSeq * kSeq];

// Second copy of the weights of the FCs that skip zero columns, grouped by input
// column (hw/srcs/mm_array.v): W'[n / 32][k][n % 32]. Built once during setup.
const int kMaxWg = 8, kWgK = 2048, kWgN = 512;
alignas(4096) int8_t g_wg[kMaxWg][kWgK * kWgN];
int g_nwg = 0;

void build_wg(const int8_t* w, int8_t* dst) {
  for (int b = 0; b < kWgN; b += 32)
    for (int n = b; n < b + 32; n += 4) {
      const uint32_t* s[4];
      for (int i = 0; i < 4; ++i) s[i] = reinterpret_cast<const uint32_t*>(w + (n + i) * kWgK);
      uint32_t* d = reinterpret_cast<uint32_t*>(dst + b * kWgK + (n - b));
      for (int k = 0; k < kWgK / 4; ++k, d += 32) {        // 4 x 4 byte transpose
        const uint32_t a0 = s[0][k], a1 = s[1][k], a2 = s[2][k], a3 = s[3][k];
        const uint32_t l0 = (a0 & 0x00FF00FFu) | ((a1 & 0x00FF00FFu) << 8);
        const uint32_t h0 = ((a0 >> 8) & 0x00FF00FFu) | (a1 & 0xFF00FF00u);
        const uint32_t l1 = (a2 & 0x00FF00FFu) | ((a3 & 0x00FF00FFu) << 8);
        const uint32_t h1 = ((a2 >> 8) & 0x00FF00FFu) | (a3 & 0xFF00FF00u);
        d[0]  = (l0 & 0xFFFFu) | (l1 << 16);
        d[8]  = (h0 & 0xFFFFu) | (h1 << 16);
        d[16] = (l0 >> 16) | (l1 & 0xFFFF0000u);
        d[24] = (h0 >> 16) | (h1 & 0xFFFF0000u);
      }
    }
}

// ---------------------------------------------------------------------------
// recording
// ---------------------------------------------------------------------------
void record_tensor(int idx, const TfLiteTensor* t) {
  if (idx < 0 || t == nullptr) return;
  if (idx >= kMaxTensors) { g_overflow = true; return; }
  TInfo& i = g_t[idx];
  i.scale = t->params.scale;
  i.zp = t->params.zero_point;
  i.flat = (int32_t)tflite::NumElements(t);
  i.rank = (int16_t)t->dims->size;
  i.type = (int16_t)t->type;
  for (int d = 0; d < 4; ++d)
    i.dims[d] = d < t->dims->size ? t->dims->data[d] : 1;
  i.npu = false;
  i.cdata = tflite::IsConstantTensor(t) ? t->data.raw : nullptr;
}

void record_op(int kind, TfLiteContext* context, TfLiteNode* node) {
  if (g_nops >= kMaxOps) { g_overflow = true; return; }
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  OpRec& o = g_ops[g_nops++];
  o.node = node;
  o.kind = (int16_t)kind;
  o.action = kRunKernel;
  o.macro = -1;
  o.rows = 0;
  o.ln = -1;
  o.zero = 0;
  o.wg = 0;
  for (int i = 0; i < 3; ++i) {
    o.in[i] = -1;
    if (i < node->inputs->size && node->inputs->data[i] >= 0) {
      o.in[i] = (int16_t)node->inputs->data[i];
      TfLiteTensor* t = mc->AllocateTempInputTensor(node, i);
      record_tensor(o.in[i], t);
      if (t) mc->DeallocateTempTfLiteTensor(t);
    }
  }
  o.out = (int16_t)node->outputs->data[0];
  TfLiteTensor* t = mc->AllocateTempOutputTensor(node, 0);
  record_tensor(o.out, t);
  if (t) mc->DeallocateTempTfLiteTensor(t);
}

int num_consumers(int tensor) {
  int n = 0;
  for (int i = 0; i < g_nops; ++i)
    for (int k = 0; k < 3; ++k) n += (g_ops[i].in[k] == tensor);
  return n;
}

bool is(int i, int kind) { return i < g_nops && g_ops[i].kind == kind; }

// ---------------------------------------------------------------------------
// scalar models of the reference kernels (used to build tables)
// ---------------------------------------------------------------------------
inline int32_t clamp8(int32_t v) { return std::min<int32_t>(127, std::max<int32_t>(-128, v)); }

struct AddQ { int32_t o1, o2, ls, m1, m2, mo, oo; int s1, s2, so; };

AddQ add_q(const OpRec& o) {
  AddQ q;
  if (o.kind == kAamlAdd) {
    const auto* d = static_cast<const tflite::OpDataAdd*>(o.node->user_data);
    q.o1 = d->input1_offset; q.o2 = d->input2_offset; q.ls = d->left_shift;
    q.m1 = d->input1_multiplier; q.s1 = d->input1_shift;
    q.m2 = d->input2_multiplier; q.s2 = d->input2_shift;
    q.mo = d->output_multiplier; q.so = d->output_shift; q.oo = d->output_offset;
  } else {
    const auto* d = static_cast<const tflite::OpDataSub*>(o.node->user_data);
    q.o1 = d->input1_offset; q.o2 = d->input2_offset; q.ls = d->left_shift;
    q.m1 = d->input1_multiplier; q.s1 = d->input1_shift;
    q.m2 = d->input2_multiplier; q.s2 = d->input2_shift;
    q.mo = d->output_multiplier; q.so = d->output_shift; q.oo = d->output_offset;
  }
  return q;
}
bool act_none(const OpRec& o) {
  if (o.kind == kAamlAdd) {
    const auto* d = static_cast<const tflite::OpDataAdd*>(o.node->user_data);
    return d->output_activation_min == -128 && d->output_activation_max == 127;
  }
  if (o.kind == kAamlSub) {
    const auto* d = static_cast<const tflite::OpDataSub*>(o.node->user_data);
    return d->output_activation_min == -128 && d->output_activation_max == 127;
  }
  const auto* d = static_cast<const tflite::OpDataMul*>(o.node->user_data);
  return d->output_activation_min == -128 && d->output_activation_max == 127;
}
inline int32_t term(int32_t v, int32_t off, int32_t ls, int32_t m, int s) {
  return MultiplyByQuantizedMultiplier((v + off) * (1 << ls), m, s);
}
inline int32_t add_eval(const AddQ& q, int32_t a, int32_t b) {
  return clamp8(MultiplyByQuantizedMultiplier(
                    term(a, q.o1, q.ls, q.m1, q.s1) +
                        term(b, q.o2, q.ls, q.m2, q.s2), q.mo, q.so) + q.oo);
}

const tflite::OpDataMul* mul_d(const OpRec& o) {
  return static_cast<const tflite::OpDataMul*>(o.node->user_data);
}
inline int32_t mul_eval(const tflite::OpDataMul& d, int32_t a, int32_t b) {
  return clamp8(MultiplyByQuantizedMultiplier(
                    (a - d.input1_zero_point) * (b - d.input2_zero_point),
                    d.output_multiplier, d.output_shift) + d.output_zero_point);
}

// Requantisers implemented by mbqm.v: positive multiplier, shift in [-31, 0]
bool rq_ok(int32_t mult, int shift) {
  return mult >= 0 && shift <= 0 && shift >= -31;
}

// reference_ops::QuantizedMeanOrSum, mean over 512 int8 values
struct MeanQ { float scale, bias; int32_t zp; float n; };
int32_t mean_eval(const MeanQ& q, int32_t sum) {
  const float float_mean = static_cast<float>(sum) / q.n;
  float r = std::min(tflite::TfLiteRound(float_mean * q.scale + q.bias) +
                         static_cast<float>(q.zp), 127.0f);
  r = std::max(r, -128.0f);
  return static_cast<int8_t>(r);
}
// th[i] = smallest row sum whose mean quantises to at least -127 + i. The
// function is monotonic in sum, so the unit only needs a binary search.
void mean_thresholds(const MeanQ& q, int n, uint32_t* th) {
  const int32_t lo = -128 * n, hi = 127 * n;
  int32_t s = lo;
  for (int i = 0; i < 255; ++i) {
    const int32_t target = -127 + i;
    // real-valued inverse, then walk to the exact boundary
    const float g = ((float)target - 0.5f - (float)q.zp - q.bias) / q.scale * q.n;
    int32_t e = g < (float)s ? s : g > (float)hi ? hi : (int32_t)g;
    while (e > s && mean_eval(q, e) >= target) --e;
    while (e <= hi && mean_eval(q, e) < target) ++e;
    th[i] = (uint32_t)e;            // hi + 1 if unreachable (fits 18 bits)
    s = std::max<int32_t>(lo, e - 1);
  }
  th[255] = (uint32_t)(hi + 1);
}
MeanQ mean_q(const TInfo& in, const TInfo& out, int n) {
  MeanQ q;
  q.scale = in.scale / out.scale;
  q.bias = -in.zp * q.scale;
  q.zp = out.zp;
  q.n = (float)n;
  return q;
}

// elementwise.cc RsqrtEvalQuantized
int32_t rsqrt_eval(const TInfo& in, const TInfo& out, int32_t v) {
  const double scale =
      1. / static_cast<double>((std::sqrt(in.scale) * out.scale));
  int32_t mult; int shift;
  tflite::QuantizeMultiplier(scale, &mult, &shift);
  const int32_t value = v - in.zp;
  const int kShift = 20;
  if (value <= 0) return 127;
  int32_t im; int is;
  tflite::GetInvSqrtQuantizedMultiplierExp(value, tflite::kReverseShift, &im, &is);
  const int32_t data = MultiplyByQuantizedMultiplier((int32_t)1, im, is + kShift);
  return clamp8(MultiplyByQuantizedMultiplier(data, mult, shift - kShift) + out.zp);
}

// ---------------------------------------------------------------------------
// pattern: residual ADD + LayerNorm
// ---------------------------------------------------------------------------
bool match_ln(int i) {
  static const int8_t kinds[11] = {kAamlAdd, kAamlMean, kAamlSqDiff, kAamlMean,
                                   kAamlAdd, kAamlRsqrt, kAamlMul, kAamlMul,
                                   kAamlMul, kAamlSub, kAamlAdd};
  if (g_nln >= kMaxLn) return false;
  for (int k = 0; k < 11; ++k)
    if (!is(i + k, kinds[k]) || g_ops[i + k].action != kRunKernel) return false;
  const OpRec* o = &g_ops[i];
  const int x = o[0].out, m = o[1].out, sq = o[2].out, v = o[3].out;
  const int ve = o[4].out, s = o[5].out, g = o[6].out, a = o[7].out;
  const int b = o[8].out, d = o[9].out, y = o[10].out;
  if (o[1].in[0] != x || o[2].in[0] != x || o[2].in[1] != m || o[3].in[0] != sq ||
      o[4].in[0] != v || o[5].in[0] != ve || o[6].in[0] != s || o[7].in[0] != x ||
      o[7].in[1] != g || o[8].in[0] != m || o[8].in[1] != g || o[9].in[1] != b ||
      o[10].in[0] != a || o[10].in[1] != d)
    return false;
  const int cols = g_t[x].dims[g_t[x].rank - 1];
  const int rows = g_t[x].flat / cols;
  const TInfo &tg = g_t[o[6].in[1]], &tb = g_t[o[9].in[0]], &te = g_t[o[4].in[1]];
  const int32_t* ax1 = static_cast<const int32_t*>(g_t[o[1].in[1]].cdata);
  const int32_t* ax2 = static_cast<const int32_t*>(g_t[o[3].in[1]].cdata);
  const int last = g_t[x].rank - 1;
  if (cols != kDim || rows < 1 || rows > 1000 || g_t[x].type != kTfLiteInt8 ||
      g_t[o[0].in[0]].flat != g_t[x].flat || g_t[o[0].in[1]].flat != g_t[x].flat ||
      g_t[y].flat != g_t[x].flat || g_t[m].flat != rows || g_t[v].flat != rows ||
      g_t[s].flat != rows || tg.flat != cols || tb.flat != cols || te.flat != 1 ||
      !tg.cdata || !tb.cdata || !te.cdata || !ax1 || !ax2 ||
      g_t[o[1].in[1]].flat != 1 || g_t[o[3].in[1]].flat != 1 ||
      (*ax1 != last && *ax1 != -1) || (*ax2 != last && *ax2 != -1))
    return false;
  // intermediates must not be visible outside the pattern
  if (num_consumers(x) != 3 || num_consumers(m) != 2 || num_consumers(sq) != 1 ||
      num_consumers(v) != 1 || num_consumers(ve) != 1 || num_consumers(s) != 1 ||
      num_consumers(g) != 2 || num_consumers(a) != 1 || num_consumers(b) != 1 ||
      num_consumers(d) != 1)
    return false;
  // EvalIntegerMean takes another path when input and output params are equal
  if ((g_t[x].zp == g_t[m].zp && g_t[x].scale == g_t[m].scale) ||
      (g_t[sq].zp == g_t[v].zp && g_t[sq].scale == g_t[v].scale))
    return false;
  for (int k = 0; k < 11; ++k)
    if ((o[k].kind == kAamlAdd || o[k].kind == kAamlSub || o[k].kind == kAamlMul) &&
        !act_none(o[k]))
      return false;

  uint32_t* p = g_ln_p[g_nln];
  memset(p, 0, sizeof(g_ln_p[0]));
  const AddQ q0 = add_q(o[0]), qe = add_q(o[4]), qd = add_q(o[9]), qy = add_q(o[10]);
  const tflite::OpDataMul &mg = *mul_d(o[6]), &ma = *mul_d(o[7]), &mb = *mul_d(o[8]);
  // SQUARED_DIFFERENCE parameters (squared_difference.cc Prepare)
  int32_t sm1, sm2, smo; int ss1, ss2, sso;
  const int32_t sls = 7;
  {
    const double tw = 2.0 * static_cast<double>(std::max(g_t[x].scale, g_t[m].scale));
    tflite::QuantizeMultiplierSmallerThanOneExp(static_cast<double>(g_t[x].scale) / tw, &sm1, &ss1);
    tflite::QuantizeMultiplierSmallerThanOneExp(static_cast<double>(g_t[m].scale) / tw, &sm2, &ss2);
    tflite::QuantizeMultiplierSmallerThanOneExp(
        (tw * tw) / static_cast<double>((1 << sls * 2) * g_t[sq].scale), &smo, &sso);
  }
  if (!rq_ok(q0.mo, q0.so) || !rq_ok(smo, sso) || !rq_ok(mg.output_multiplier, mg.output_shift) ||
      !rq_ok(ma.output_multiplier, ma.output_shift) || !rq_ok(mb.output_multiplier, mb.output_shift) ||
      !rq_ok(qd.mo, qd.so) || !rq_ok(qy.mo, qy.so))
    return false;
  if (ma.input2_zero_point != mb.input2_zero_point) return false;
  p[0] = q0.mo; p[1] = -q0.so; p[2] = q0.oo;
  p[3] = smo;   p[4] = -sso;   p[5] = g_t[sq].zp;
  p[6] = mg.output_multiplier;  p[7] = -mg.output_shift;  p[8] = mg.output_zero_point;
  p[9] = -mg.input1_zero_point; p[10] = -mg.input2_zero_point;
  p[11] = ma.output_multiplier; p[12] = -ma.output_shift; p[13] = ma.output_zero_point;
  p[14] = -ma.input1_zero_point; p[15] = -ma.input2_zero_point;
  p[16] = mb.output_multiplier; p[17] = -mb.output_shift; p[18] = mb.output_zero_point;
  p[19] = -mb.input1_zero_point;
  p[20] = qd.mo; p[21] = -qd.so; p[22] = qd.oo;
  p[23] = qy.mo; p[24] = -qy.so; p[25] = qy.oo;
  uint8_t* stab = reinterpret_cast<uint8_t*>(p + 32);
  const int8_t eps = *static_cast<const int8_t*>(te.cdata);
  for (int u = 0; u < 256; ++u) {
    const int32_t w = (int8_t)u;
    stab[u] = (uint8_t)rsqrt_eval(g_t[ve], g_t[s], add_eval(qe, w, eps));
    p[256 + u] = term(w, q0.o1, q0.ls, q0.m1, q0.s1);
    p[512 + u] = term(w, q0.o2, q0.ls, q0.m2, q0.s2);
    p[1024 + u] = term(w, -g_t[m].zp, sls, sm2, ss2);
    p[1280 + u] = term(w, -g_t[x].zp, sls, sm1, ss1);
    p[1792 + u] = term(w, qy.o1, qy.ls, qy.m1, qy.s1);
    p[2048 + u] = term(w, qy.o2, qy.ls, qy.m2, qy.s2);
    p[2304 + u] = term(w, qd.o2, qd.ls, qd.m2, qd.s2);
  }
  memcpy(p + 96, tg.cdata, cols);
  const int8_t* beta = static_cast<const int8_t*>(tb.cdata);
  for (int c = 0; c < cols; ++c)
    p[2560 + c] = term(beta[c], qd.o1, qd.ls, qd.m1, qd.s1);
  mean_thresholds(mean_q(g_t[x], g_t[m], cols), cols, p + 768);
  mean_thresholds(mean_q(g_t[sq], g_t[v], cols), cols, p + 1536);

  LnMacro& L = g_ln[g_nln];
  L.a = o[0].in[0]; L.b = o[0].in[1]; L.y = y; L.rows = rows; L.cols = cols;
  for (int k = 0; k < 10; ++k) g_ops[i + k].action = kNop;
  g_ops[i + 10].action = kRunLn;
  g_ops[i + 10].macro = (int16_t)g_nln++;
  return true;
}

// ---------------------------------------------------------------------------
// pattern: self attention
// ---------------------------------------------------------------------------
bool perm_is(int t, int a, int b, int c, int d) {
  const int32_t* p = static_cast<const int32_t*>(g_t[t].cdata);
  return p && g_t[t].flat == 4 && p[0] == a && p[1] == b && p[2] == c && p[3] == d;
}
bool dims_are(int t, int a, int b, int c, int d) {
  const TInfo& i = g_t[t];
  return i.rank == 4 && i.dims[0] == a && i.dims[1] == b && i.dims[2] == c && i.dims[3] == d;
}
bool fc_ok(const OpRec& o, int rows, int k, int n) {
  const TInfo& w = g_t[o.in[1]];
  return o.kind == kAamlFc && g_t[o.in[0]].type == kTfLiteInt8 && w.type == kTfLiteInt8 &&
         w.cdata && w.rank == 2 && w.dims[0] == n && w.dims[1] == k &&
         g_t[o.in[0]].flat == rows * k && g_t[o.out].flat == rows * n &&
         (o.in[2] < 0 || (g_t[o.in[2]].cdata && g_t[o.in[2]].type == kTfLiteInt32)) &&
         npu_mm_aligned(w.cdata, w.cdata, o.in[2] < 0 ? nullptr : g_t[o.in[2]].cdata, nullptr) &&
         npu_mm_supported(rows, k, n);
}
Rq bmm_rq(const OpRec& o) {
  Rq r;
  const double in_prod = static_cast<double>(g_t[o.in[0]].scale * g_t[o.in[1]].scale);
  tflite::QuantizeMultiplier(in_prod / static_cast<double>(g_t[o.out].scale), &r.mult, &r.shift);
  return r;
}

// score chain value for raw score x and mask value v
int32_t chain_eval(const AttMacro& A, int32_t x, int32_t v) {
  const OpRec &om = g_ops[A.mul], &o1 = g_ops[A.add1], &o2 = g_ops[A.add2];
  const int8_t c1 = *static_cast<const int8_t*>(g_t[om.in[1]].cdata);
  const int8_t c2 = *static_cast<const int8_t*>(g_t[o2.in[1]].cdata);
  return add_eval(add_q(o2), add_eval(add_q(o1), mul_eval(*mul_d(om), x, c1), v), c2);
}
void build_class_lut(int att, int cls, int8_t v) {
  uint8_t* lut = reinterpret_cast<uint8_t*>(g_sm_p[att] + 128 + 64 * cls);
  for (int u = 0; u < 256; ++u) lut[u] = (uint8_t)chain_eval(g_att[att], (int8_t)u, v);
  g_att[att].cls_val[cls] = v;
  g_att[att].cls_const[cls] = true;
  for (int u = 1; u < 256; ++u)
    if (lut[u] != lut[0]) g_att[att].cls_const[cls] = false;
}

bool match_att(int i) {
  static const int8_t kinds[17] = {
      kAamlFc, kAamlReshape, kAamlTranspose, kAamlFc, kAamlReshape, kAamlTranspose,
      kAamlBmm, kAamlMul, kAamlAdd, kAamlAdd, kAamlSoftmax, kAamlFc, kAamlReshape,
      kAamlTranspose, kAamlBmm, kAamlTranspose, kAamlReshape};
  if (g_natt >= kMaxAtt) return false;
  for (int k = 0; k < 17; ++k)
    if (!is(i + k, kinds[k]) || g_ops[i + k].action != kRunKernel) return false;
  const OpRec* o = &g_ops[i];
  const int x = o[0].in[0];
  const int R = g_t[x].flat / kDim;
  if (R < 1 || R > 125 + 3 || !fc_ok(o[0], R, kDim, kDim) || !fc_ok(o[3], R, kDim, kDim) ||
      !fc_ok(o[11], R, kDim, kDim) || o[3].in[0] != x || o[11].in[0] != x)
    return false;
  // the three products share X and its row constants
  if (g_t[o[0].in[1]].zp != g_t[o[3].in[1]].zp || g_t[o[0].in[1]].zp != g_t[o[11].in[1]].zp)
    return false;
  for (int k = 0; k < 16; ++k)
    if (num_consumers(o[k].out) != 1) return false;
  static const int8_t link[][3] = {  // {op, input slot, producer}
      {1, 0, 0}, {2, 0, 1}, {4, 0, 3}, {5, 0, 4}, {6, 0, 5}, {6, 1, 2}, {7, 0, 6},
      {8, 0, 7}, {9, 0, 8}, {10, 0, 9}, {12, 0, 11}, {13, 0, 12}, {14, 0, 10},
      {14, 1, 13}, {15, 0, 14}, {16, 0, 15}};
  for (unsigned k = 0; k < sizeof(link) / 3; ++k)
    if (o[link[k][0]].in[link[k][1]] != o[link[k][2]].out) return false;
  static const int8_t tr[4] = {2, 5, 13, 15};
  for (int k = 0; k < 4; ++k)
    if (!perm_is(o[tr[k]].in[1], 0, 2, 1, 3)) return false;
  if (!dims_are(o[2].out, 1, kHeads, R, kHead) || !dims_are(o[5].out, 1, kHeads, R, kHead) ||
      !dims_are(o[13].out, 1, kHeads, R, kHead) || !dims_are(o[6].out, 1, kHeads, R, R) ||
      !dims_are(o[14].out, 1, kHeads, R, kHead) || !dims_are(o[15].out, 1, R, kHeads, kHead) ||
      g_t[o[16].out].flat != R * kDim)
    return false;
  const auto* b1 = static_cast<const TfLiteBatchMatMulParams*>(o[6].node->builtin_data);
  const auto* b2 = static_cast<const TfLiteBatchMatMulParams*>(o[14].node->builtin_data);
  if (b1->adj_x || !b1->adj_y || b2->adj_x || b2->adj_y) return false;
  const int mask = o[8].in[1];
  if (g_t[o[7].in[1]].flat != 1 || !g_t[o[7].in[1]].cdata || g_t[o[9].in[1]].flat != 1 ||
      !g_t[o[9].in[1]].cdata || g_t[mask].flat != R || g_t[mask].rank < 1 ||
      g_t[mask].dims[g_t[mask].rank - 1] != R || g_t[mask].cdata ||
      !act_none(o[7]) || !act_none(o[8]) || !act_none(o[9]))
    return false;
  if (g_t[o[10].out].zp != -128 || g_t[o[14].in[0]].zp != -128) return false;

  AttMacro& A = g_att[g_natt];
  A.fc[0] = i; A.fc[1] = i + 3; A.fc[2] = i + 11;
  A.x = x; A.y = o[16].out; A.mask = mask; A.rows = R;
  A.b1 = bmm_rq(o[6]); A.b2 = bmm_rq(o[14]);
  A.b1_xo = -g_t[o[6].in[0]].zp;  A.b1_wo = -g_t[o[6].in[1]].zp;  A.b1_yo = g_t[o[6].out].zp;
  A.b2_xo = -g_t[o[14].in[0]].zp; A.b2_wo = -g_t[o[14].in[1]].zp; A.b2_yo = g_t[o[14].out].zp;
  A.mul = i + 7; A.add1 = i + 8; A.add2 = i + 9;
  A.one_row = false;
  A.proj = is(i + 17, kAamlFc) && o[17].in[0] == A.y && num_consumers(A.y) == 1 &&
           fc_ok(o[17], R, kDim, kDim) ? i + 17 : -1;

  uint32_t* p = g_sm_p[g_natt];
  memset(p, 0, sizeof(g_sm_p[0]));
  build_class_lut(g_natt, 0, -128);     // masked position
  build_class_lut(g_natt, 1, 127);      // attended position
  // exp tables of the int8 softmax (index = max - z)
  const auto* sp = static_cast<const tflite::SoftmaxParams*>(o[10].node->user_data);
  using F5 = gemmlowp::FixedPoint<int32_t, 5>;
  using F0 = gemmlowp::FixedPoint<int32_t, 0>;
  for (int d = 0; d < 256; ++d) {
    if (-d < sp->diff_min) continue;    // contributes nothing, outputs -128
    const F0 e = gemmlowp::exp_on_negative_values(F5::FromRaw(
        tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
            -d, sp->input_multiplier, sp->input_left_shift)));
    p[256 + d] = (uint32_t)gemmlowp::Rescale<12>(e).raw();
    p[512 + d] = (uint32_t)e.raw();
  }
  for (int k = 0; k < 16; ++k) g_ops[i + k].action = kNop;
  g_ops[i + 16].action = kRunAtt;
  g_ops[i + 16].macro = (int16_t)g_natt++;
  return true;
}

// ---------------------------------------------------------------------------
// execution
// ---------------------------------------------------------------------------
template <typename T>
T* tdata(TfLiteContext* c, int t) {
  return tflite::micro::GetTensorData<T>(c->GetEvalTensor(c, t));
}

void run_ln(TfLiteContext* c, const LnMacro& L, const uint32_t* p) {
  const int8_t* a = tdata<int8_t>(c, L.a);
  const int8_t* b = tdata<int8_t>(c, L.b);
  int8_t* y = tdata<int8_t>(c, L.y);
  const uint32_t sz = (uint32_t)(L.rows * L.cols);
  // rows are written after they have been read; an output that starts above
  // an overlapping input would overwrite rows that are still needed
  // (a repeated row is read once, before the first output row is written)
  const bool bad = (L.rep != 1 && y > a && y < a + sz) || (L.rep != 2 && y > b && y < b + sz);
  int8_t* dst = bad ? g_ss : y;
  npu_ln_run(a, b, dst, p, L.rows, L.cols, L.rep);
  if (bad) npu_cp_run(dst, y, (int)(sz / 4), 1, 1, 0, 0, 0, 0);
}

void fc_launch(TfLiteContext* c, const OpRec& o, int8_t* y, int m, int k, int n,
               bool keep_x, bool trn, int rstride, int tstride, int zero = 0) {
  const auto* d = static_cast<const tflite::OpDataFullyConnected*>(o.node->user_data);
  npu_mm_config(m, k, n, -d->input_zero_point, -d->filter_zero_point, d->output_zero_point,
                d->output_multiplier, d->output_shift, d->output_activation_min,
                d->output_activation_max, o.in[2] >= 0, keep_x, trn, rstride, tstride, zero);
  if (zero & kMmGather) npu_mm_grouped(g_wg[o.wg]);
  npu_mm_start(tdata<int8_t>(c, o.in[0]), static_cast<const int8_t*>(g_t[o.in[1]].cdata),
               o.in[2] >= 0 ? static_cast<const int32_t*>(g_t[o.in[2]].cdata) : nullptr, y);
  npu_wait();
}

// class bits of the mask columns; false if the mask has more than two values
bool set_mask_classes(int att, const int8_t* mask, int n) {
  AttMacro& A = g_att[att];
  uint32_t* p = g_sm_p[att];
  int8_t v[2] = {A.cls_val[0], A.cls_val[1]};
  bool used[2] = {false, false};
  uint32_t bits[4] = {0, 0, 0, 0};
  for (int c = 0; c < n; ++c) {
    int k;
    if (used[0] && mask[c] == v[0]) k = 0;
    else if (used[1] && mask[c] == v[1]) k = 1;
    else if (mask[c] == A.cls_val[0] && !used[0]) k = 0;
    else if (mask[c] == A.cls_val[1] && !used[1]) k = 1;
    else if (!used[0]) k = 0;
    else if (!used[1]) k = 1;
    else return false;
    used[k] = true; v[k] = mask[c];
    bits[c >> 5] |= (uint32_t)k << (c & 31);
  }
  for (int k = 0; k < 2; ++k)
    if (used[k] && v[k] != A.cls_val[k]) {
      build_class_lut(att, k, v[k]);
      npu_clean_lines(p + 128 + 64 * k, 256);
    }
  memcpy(p, bits, sizeof(bits));
  npu_clean_lines(p, 16);
  A.cls_used[0] = used[0]; A.cls_used[1] = used[1];
  return true;
}

// More than two mask values: apply the chain in software and give the softmax
// unit an identity table (never needed for a 0/1 attention mask).
void general_mask(int att, const int8_t* mask, int rows) {
  AttMacro& A = g_att[att];
  npu_flush_lines(g_ss, sizeof(g_ss));
  static uint8_t lut[256];
  static bool done[125 + 3];
  memset(done, 0, sizeof(done));
  for (int c = 0; c < rows; ++c) {
    if (done[c]) continue;
    for (int u = 0; u < 256; ++u) lut[u] = (uint8_t)chain_eval(A, (int8_t)u, mask[c]);
    for (int k = c; k < rows; ++k) {
      if (mask[k] != mask[c]) continue;
      done[k] = true;
      for (int h = 0; h < kHeads; ++h)
        for (int r = 0; r < rows; ++r) {
          int8_t* e = &g_ss[(h * rows + r) * kSeq + k];
          *e = (int8_t)lut[(uint8_t)*e];
        }
    }
  }
  uint32_t* p = g_sm_p[att];
  memset(p, 0, 16);
  for (int u = 0; u < 256; ++u) reinterpret_cast<uint8_t*>(p + 128)[u] = (uint8_t)u;
  npu_clean_lines(p, 1024);
  npu_clean_lines(g_ss, sizeof(g_ss));
}

// The score chain maps every possible int8 score to one value per mask class,
// so the softmax output does not depend on Q or K and is the same for every
// head and query row. Compute one probability row and one output row; the
// projection that follows broadcasts its result (see kRunFc).
void run_att_const(TfLiteContext* c, int att) {
  AttMacro& A = g_att[att];
  const int R = A.rows;
  fc_launch(c, g_ops[A.fc[2]], g_sv, R, kDim, kDim, false, true, kSeq, kHead * kSeq);
  npu_sm_run(g_ss, g_sa, g_sm_p[att], 1, R);     // g_ss: any value gives the same row
  npu_mm_config(1, kSeq, kHead, A.b2_xo, A.b2_wo, A.b2_yo, A.b2.mult, A.b2.shift, -128, 127,
                false, false, false, kDim, 64);
  int8_t* y = tdata<int8_t>(c, A.y);
  for (int h = 0; h < kHeads; ++h) {
    npu_mm_start(g_sa, g_sv + h * kHead * kSeq, nullptr, y + h * kHead);
    npu_wait();
  }
  A.one_row = true;
}

void run_att(TfLiteContext* c, int att) {
  AttMacro& A = g_att[att];
  const int R = A.rows;
  const int8_t* mask = tdata<int8_t>(c, A.mask);
  const bool two = set_mask_classes(att, mask, R);
  A.one_row = false;
  if (two && A.proj >= 0 && (!A.cls_used[0] || A.cls_const[0]) &&
      (!A.cls_used[1] || A.cls_const[1])) {
    run_att_const(c, att);
    return;
  }
  // K and Q in head-major layout, V transposed per head (all share X)
  fc_launch(c, g_ops[A.fc[0]], g_sk, R, kDim, kDim, false, false, kHead, R * kHead);
  fc_launch(c, g_ops[A.fc[1]], g_sq, R, kDim, kDim, true, false, kHead, R * kHead);
  fc_launch(c, g_ops[A.fc[2]], g_sv, R, kDim, kDim, true, true, kSeq, kHead * kSeq);
  // scores = Q K^T, one run per head
  npu_mm_config(R, kHead, R, A.b1_xo, A.b1_wo, A.b1_yo, A.b1.mult, A.b1.shift, -128, 127,
                false, false, false, kSeq, 64);
  for (int h = 0; h < kHeads; ++h) {
    npu_mm_start(g_sq + h * R * kHead, g_sk + h * R * kHead, nullptr, g_ss + h * R * kSeq);
    npu_wait();
  }
  if (!two) general_mask(att, mask, R);
  npu_sm_run(g_ss, g_sa, g_sm_p[att], kHeads * R, R);
  if (!two) {                            // restore the tables for the next run
    build_class_lut(att, 0, -128);
    build_class_lut(att, 1, 127);
    npu_clean_lines(g_sm_p[att] + 128, 512);
  }
  // A V: columns R..127 of A are -128 (= quantised 0), so K = 128 is exact
  npu_mm_config(R, kSeq, kHead, A.b2_xo, A.b2_wo, A.b2_yo, A.b2.mult, A.b2.shift, -128, 127,
                false, false, false, kDim, 64);
  int8_t* y = tdata<int8_t>(c, A.y);
  for (int h = 0; h < kHeads; ++h) {
    npu_mm_start(g_sa + h * R * kSeq, g_sv + h * kHead * kSeq, nullptr, y + h * kHead);
    npu_wait();
  }
}

// ---------------------------------------------------------------------------
// small single-operator shortcuts
// ---------------------------------------------------------------------------
bool gather_ok(const OpRec& o) {
  const TInfo &t = g_t[o.in[0]], &ix = g_t[o.in[1]];
  if (t.type != kTfLiteInt8 || t.rank != 2 || !t.cdata || (t.dims[1] & 3) ||
      ix.type != kTfLiteInt32 || g_t[o.out].flat != ix.flat * t.dims[1])
    return false;
  const auto* p = static_cast<const TfLiteGatherParams*>(o.node->builtin_data);
  return p->axis == 0 && p->batch_dims == 0;
}
bool run_gather(TfLiteContext* c, const OpRec& o) {
  const TInfo &t = g_t[o.in[0]], &ix = g_t[o.in[1]];
  const int8_t* src = static_cast<const int8_t*>(t.cdata);
  const int32_t* idx = tdata<int32_t>(c, o.in[1]);
  int8_t* dst = tdata<int8_t>(c, o.out);
  if (((uintptr_t)src | (uintptr_t)dst) & 3) return false;
  for (int i = 0; i < ix.flat; ++i)
    if (idx[i] < 0 || idx[i] >= t.dims[0]) return false;
  for (int i = 0; i < ix.flat;) {
    // equal consecutive ids (padding) become one multi-row copy
    int n = 1;
    while (i + n < ix.flat && idx[i + n] == idx[i]) ++n;
    npu_cp_run(src + (size_t)idx[i] * t.dims[1], dst + (size_t)i * t.dims[1],
               t.dims[1] / 4, n, 1, 0, t.dims[1], 0, 0);
    i += n;
  }
  return true;
}

int8_t g_tanh_lut[256];
int g_tanh_op = -1;

// TANH is a pure function of one int8 value: sample the kernel once.
void build_tanh(int i) {
  const OpRec& o = g_ops[i];
  if (g_t[o.in[0]].type != kTfLiteInt8 || g_t[o.out].type != kTfLiteInt8 ||
      g_t[o.in[0]].flat < 256 || g_t[o.out].flat != g_t[o.in[0]].flat)
    return;
  int8_t* s = tdata<int8_t>(g_ctx, o.in[0]);
  int8_t* d = tdata<int8_t>(g_ctx, o.out);
  for (int k = 0; k < g_t[o.in[0]].flat; ++k) s[k] = (int8_t)k;
  if (g_orig[kAamlTanh].invoke(g_ctx, o.node) != kTfLiteOk) return;
  memcpy(g_tanh_lut, d, 256);
  g_tanh_op = i;
}

int find_op(TfLiteNode* node) {
  if (g_cursor < g_nops && g_ops[g_cursor].node == node) return g_cursor;
  for (int i = 0; i < g_nops; ++i)
    if (g_ops[i].node == node) return i;
  return -1;
}

void make_plan();

// Before a macro: write back whatever CPU kernels produced since the last one.
inline void macro_fence() {
  if (g_cpu_wrote) npu_fence();
  g_cpu_wrote = false;
}

TfLiteStatus plan_eval(int kind, TfLiteContext* c, TfLiteNode* node) {
  if (!g_final) make_plan();
  const int i = find_op(node);
  if (i < 0) return g_orig[kind].invoke(c, node);
  g_cursor = i + 1;
  OpRec& o = g_ops[i];
  switch (o.action) {
    case kNop: return kTfLiteOk;
    case kRunLn:
      macro_fence();
      run_ln(c, g_ln[o.macro], g_ln_p[o.macro]);
      return kTfLiteOk;
    case kRunAtt:
      macro_fence();
      run_att(c, o.macro);
      return kTfLiteOk;
    case kRunFc: {
      macro_fence();
      const TInfo& w = g_t[o.in[1]];
      const int rows = g_t[o.in[0]].flat / w.dims[1], n = w.dims[0];
      const bool same = o.macro >= 0 && g_att[o.macro].one_row;   // identical input rows
      int8_t* y = tdata<int8_t>(c, o.out);
      fc_launch(c, o, y, same || o.rows ? 1 : rows, w.dims[1], n, false, false, n, 64, same ? 0 : o.zero);
      if (o.ln >= 0) {                    // the LN repeats the row
        LnMacro& L = g_ln[o.ln];
        L.rep = !same || L.rows == 1 ? 0 : L.a == o.out ? 1 : 2;
      } else if (same && !o.rows) {
        npu_cp_run(y, y + n, n / 4, rows - 1, 1, 0, n, 0, 0);
      }
      return kTfLiteOk;
    }
    case kRunGather:
      macro_fence();
      if (run_gather(c, o)) return kTfLiteOk;
      break;                      // unusual index: use the kernel
    default: break;
  }
  if (g_nln || g_natt) {
    // The kernel reads NPU-written tensors: drop stale lines first. The output
    // is dropped too because a line may straddle an NPU-written neighbour.
    for (int k = 0; k < 3; ++k)
      if (o.in[k] >= 0 && g_t[o.in[k]].npu)
        npu_flush_lines(tdata<int8_t>(c, o.in[k]), (uint32_t)g_t[o.in[k]].flat);
    if (g_t[o.out].type == kTfLiteInt8)
      npu_flush_lines(tdata<int8_t>(c, o.out), (uint32_t)g_t[o.out].flat);
    g_cpu_wrote = true;
  }
  if (i == g_tanh_op) {
    const int8_t* s = tdata<int8_t>(c, o.in[0]);
    int8_t* d = tdata<int8_t>(c, o.out);
    for (int k = 0; k < g_t[o.out].flat; ++k) d[k] = g_tanh_lut[(uint8_t)s[k]];
    return kTfLiteOk;
  }
  return g_orig[kind].invoke(c, node);
}

template <int K>
struct Wrap {
  static TfLiteStatus Prepare(TfLiteContext* c, TfLiteNode* node) {
    if (g_final) {               // a new interpreter is being built
      g_final = false; g_nops = 0; g_overflow = false; g_cursor = 0;
      g_nln = 0; g_natt = 0; g_tanh_op = -1;
      g_cpu_wrote = true;
    }
    if (g_orig[K].prepare) {
      const TfLiteStatus s = g_orig[K].prepare(c, node);
      if (s != kTfLiteOk) return s;
    }
    g_ctx = c;
    record_op(K, c, node);
    return kTfLiteOk;
  }
  static TfLiteStatus Eval(TfLiteContext* c, TfLiteNode* node) {
    return plan_eval(K, c, node);
  }
};

template <int K>
void set_wrap(int op, TfLiteRegistration* r) {
  if (op == K) { r->prepare = Wrap<K>::Prepare; r->invoke = Wrap<K>::Eval; }
}

// Consumers of an LN / FC result that only keep token 0 ([CLS]): walk back from
// STRIDED_SLICE [:, 0, :] over  FC -> LN -> FC -> FC -> LN  and compute row 0 only.
bool slice_row0(const OpRec& o) {
  const TInfo& x = g_t[o.in[0]];
  if (o.kind != kAamlSlice || o.node->inputs->size != 4 || x.type != kTfLiteInt8 ||
      x.rank != 3 || x.dims[0] != 1 || x.dims[2] != kDim || g_t[o.out].flat != kDim)
    return false;
  const auto* p = static_cast<const TfLiteStridedSliceParams*>(o.node->builtin_data);
  const TInfo &b = g_t[o.in[1]], &e = g_t[o.in[2]];
  TfLiteTensor* st = tflite::GetMicroContext(g_ctx)->AllocateTempInputTensor(o.node, 3);
  if (!st) return false;
  bool ok = tflite::IsConstantTensor(st) && st->type == kTfLiteInt32 && tflite::NumElements(st) == 3;
  for (int d = 0; ok && d < 3; ++d) ok = st->data.i32[d] == 1;
  tflite::GetMicroContext(g_ctx)->DeallocateTempTfLiteTensor(st);
  if (!ok || !b.cdata || !e.cdata || b.type != kTfLiteInt32 || e.type != kTfLiteInt32 ||
      b.flat != 3 || e.flat != 3 || p->ellipsis_mask || p->new_axis_mask || (p->end_mask & 2))
    return false;
  const int32_t *bv = static_cast<const int32_t*>(b.cdata), *ev = static_cast<const int32_t*>(e.cdata);
  return bv[0] == 0 && bv[1] == 0 && bv[2] == 0 && ev[1] == 1;
}
int producer(int tensor) {
  for (int i = 0; i < g_nops; ++i) if (g_ops[i].out == tensor) return i;
  return -1;
}
// FC run on the NPU whose output has exactly one consumer
int private_fc(int tensor) {
  const int i = producer(tensor);
  return i >= 0 && g_ops[i].kind == kAamlFc && g_ops[i].action == kRunFc &&
         num_consumers(tensor) == 1 ? i : -1;
}
void plan_cls_row(int slice) {
  if (!slice_row0(g_ops[slice]) || num_consumers(g_ops[slice].in[0]) != 1) return;
  const int l2 = producer(g_ops[slice].in[0]);
  if (l2 < 0 || g_ops[l2].action != kRunLn) return;
  LnMacro& L2 = g_ln[g_ops[l2].macro];
  for (int s = 0; s < 2; ++s) {
    const int f2 = private_fc(s ? L2.b : L2.a);
    const int f1 = f2 < 0 ? -1 : private_fc(g_ops[f2].in[0]);
    if (f1 < 0) continue;
    const int skip = s ? L2.a : L2.b;               // residual = input of the first FC
    const int l1 = producer(skip);
    if (g_ops[f1].in[0] != skip || num_consumers(skip) != 2 || l1 < 0 ||
        g_ops[l1].action != kRunLn)
      return;
    LnMacro& L1 = g_ln[g_ops[l1].macro];
    L1.rows = L2.rows = 1;
    g_ops[l1].rows = g_ops[l2].rows = g_ops[f1].rows = g_ops[f2].rows = 1;
    int pr = private_fc(L1.a);
    if (pr < 0) pr = private_fc(L1.b);
    if (pr >= 0) g_ops[pr].rows = 1;
    return;
  }
}

void make_plan() {
  g_final = true;
  g_cursor = 0;
  g_nln = g_natt = 0;
  g_aaml_fused_ln = g_aaml_fused_att = g_aaml_fused_fc = 0;
  if (!NPU_FC_AVAILABLE || !g_aaml_fuse_enable || g_overflow) return;
  for (int i = 0; i < g_nops; ++i) {
    if (match_ln(i)) { i += 10; continue; }
    if (match_att(i)) { i += 16; continue; }
  }
  g_aaml_fused_ln = (uint32_t)g_nln;
  g_aaml_fused_att = (uint32_t)g_natt;
  // remaining large FCs exchange data with NPU-written tensors only
  if (g_nln && g_natt)
    for (int i = 0; i < g_nops; ++i) {
      OpRec& o = g_ops[i];
      if (o.kind != kAamlFc || o.action != kRunKernel) continue;
      const TInfo& w = g_t[o.in[1]];
      const int rows = g_t[o.in[0]].flat / w.dims[1];
      if (rows > 1 && fc_ok(o, rows, w.dims[1], w.dims[0])) {
        o.action = kRunFc;
        ++g_aaml_fused_fc;
        for (int k = 0; k < g_natt; ++k)
          if (g_att[k].proj == i) o.macro = (int16_t)k;
      }
    }
  // the constant-attention path relies on the projection to broadcast
  for (int k = 0; k < g_natt; ++k)
    if (g_att[k].proj >= 0 && g_ops[g_att[k].proj].action != kRunFc) g_att[k].proj = -1;
  if (g_nln && g_ctx)
    for (int i = 0; i < g_nops; ++i)
      if (g_ops[i].kind == kAamlSlice) plan_cls_row(i);
  for (int k = 0; k < g_natt; ++k) {
    if (g_att[k].proj < 0) continue;
    OpRec& p = g_ops[g_att[k].proj];
    for (int l = 0; l < g_nln; ++l)
      if ((g_ln[l].a == p.out) != (g_ln[l].b == p.out) && num_consumers(p.out) == 1) p.ln = (int16_t)l;
  }
  g_nwg = 0;
  // FC -> FC (feed-forward): columns of the intermediate result that are zero in
  // every row are recorded by the first FC and left out of the second one
  for (int i = 0; i < g_nops; ++i) {
    if (g_ops[i].kind != kAamlFc || g_ops[i].action != kRunFc || g_ops[i].macro >= 0) continue;
    const int f = private_fc(g_ops[i].in[0]);
    if (f < 0 || g_ops[f].macro >= 0 || g_ops[f].rows != g_ops[i].rows) continue;
    const auto* a = static_cast<const tflite::OpDataFullyConnected*>(g_ops[f].node->user_data);
    const auto* b = static_cast<const tflite::OpDataFullyConnected*>(g_ops[i].node->user_data);
    const int n = g_t[g_ops[f].in[1]].dims[0], k = g_t[g_ops[i].in[1]].dims[1];
    if (n != k || (n & 3) || b->filter_zero_point != 0 || a->output_zero_point != b->input_zero_point)
      continue;
    g_ops[f].zero = kMmRecord;
    g_ops[i].zero = kMmSkip;
    if (g_nwg < kMaxWg && f == i - 1 && k == kWgK && g_t[g_ops[i].in[1]].dims[0] == kWgN) {
      build_wg(static_cast<const int8_t*>(g_t[g_ops[i].in[1]].cdata), g_wg[g_nwg]);
      g_ops[i].wg = (int8_t)g_nwg++;
      g_ops[i].zero = kMmSkip | kMmGather;
    }
  }
  for (int i = 0; i < g_nops; ++i) {
    OpRec& o = g_ops[i];
    if (g_nln && o.kind == kAamlGather && gather_ok(o)) o.action = kRunGather;
    if (o.action != kRunKernel && o.action != kNop) g_t[o.out].npu = true;
  }
  npu_fence();                   // tables -> DDR
}

}  // namespace

TfLiteRegistration aaml_wrap(int op, const TfLiteRegistration& orig) {
  g_orig[op] = orig;
  TfLiteRegistration r = orig;
  set_wrap<0>(op, &r);  set_wrap<1>(op, &r);  set_wrap<2>(op, &r);
  set_wrap<3>(op, &r);  set_wrap<4>(op, &r);  set_wrap<5>(op, &r);
  set_wrap<6>(op, &r);  set_wrap<7>(op, &r);  set_wrap<8>(op, &r);
  set_wrap<9>(op, &r);  set_wrap<10>(op, &r); set_wrap<11>(op, &r);
  set_wrap<12>(op, &r); set_wrap<13>(op, &r); set_wrap<14>(op, &r);
  set_wrap<15>(op, &r); set_wrap<16>(op, &r);
  return r;
}

void aaml_fuse_finalize(void) {
  if (g_final) return;
  make_plan();
  if (g_nln && g_ctx)
    for (int i = 0; i < g_nops; ++i)
      if (g_ops[i].kind == kAamlTanh && g_tanh_op < 0) build_tanh(i);
}

int aaml_op_valid_rows(const TfLiteNode* node) {
  for (int i = 0; i < g_nops; ++i) {
    if (g_ops[i].node != node) continue;
    if (g_ops[i].action == kNop) return 0;
    if (g_ops[i].action == kRunAtt && g_att[g_ops[i].macro].one_row) return 1;
    if (g_ops[i].ln >= 0 && g_ln[g_ops[i].ln].rep) return 1;
    return g_ops[i].rows ? g_ops[i].rows : -1;
  }
  return -1;
}
