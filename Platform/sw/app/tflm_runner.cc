#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model_data.h"
#include "model_io.h"
#include "npu_fc.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "aaml_fuse.h"

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

// 4 KB aligned so the arena's position can be chosen at run time
// (g_arena_off, debug menu); the default offset keeps the 16-byte alignment.
alignas(4096) uint8_t tensor_arena_raw[TENSOR_ARENA_SIZE + 4096];

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}


#ifdef PROFILE_OPS
// Per-op cycle profiler (measurement only; enabled with -DPROFILE_OPS).
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static const int kMaxOps = 400, kMaxTypes = 32;
  uint32_t BeginEvent(const char* tag) override {
    cur_tag_ = tag; npu0_ = g_npu_busy_total; cache0_ = g_npu_cache_total;
    start_ = perf_get_mcycle64(); return 0;
  }
  void EndEvent(uint32_t) override {
    uint64_t d = perf_get_mcycle64() - start_;
    if (idx_ < kMaxOps) { op_cycles_[idx_] = d; op_tag_[idx_] = cur_tag_; }
    ++idx_;
    int t = 0;
    for (; t < ntypes_; ++t) if (strcmp(types_[t], cur_tag_) == 0) break;
    if (t == ntypes_ && ntypes_ < kMaxTypes) types_[ntypes_++] = cur_tag_;
    if (t < kMaxTypes) { type_cycles_[t] += d; type_count_[t]++; }
    if (idx_ <= 400) printf("OP %d %s %llu npu=%u cache=%u\n", idx_ - 1, cur_tag_, (unsigned long long)d,
                            (unsigned)(g_npu_busy_total - npu0_), (unsigned)(g_npu_cache_total - cache0_));
  }
  void Reset() { idx_ = 0; ntypes_ = 0; memset(type_cycles_, 0, sizeof(type_cycles_)); memset(type_count_, 0, sizeof(type_count_)); }
  void Print(uint64_t total) {
    printf("\n--- OP PROFILE (by type) total=%u.%03u Mcycles ---\n", (unsigned)(total/1000000), (unsigned)((total/1000)%1000));
    for (int t = 0; t < ntypes_; ++t)
      printf("PROF %-22s n=%3u cycles=%llu (%u.%02u%%)\n", types_[t], (unsigned)type_count_[t],
             (unsigned long long)type_cycles_[t], (unsigned)(type_cycles_[t]*100/total),
             (unsigned)((type_cycles_[t]*10000/total)%100));
    printf("--- first 60 ops ---\n");
    for (int i = 0; i < 60 && i < idx_ && i < kMaxOps; ++i)
      printf("OP %3d %-20s %llu\n", i, op_tag_[i], (unsigned long long)op_cycles_[i]);
    printf("DBG qmean calls=%u fast=%u requant_cyc=%u qmean_total=%u | mean calls=%u total=%u\n",
           (unsigned)g_aaml_dbg[0], (unsigned)g_aaml_dbg[1], (unsigned)g_aaml_dbg[2],
           (unsigned)g_aaml_dbg[3], (unsigned)g_aaml_dbg[4], (unsigned)g_aaml_dbg[5]);
    printf("--- END PROFILE ---\n");
  }
 private:
  const char* cur_tag_ = "";
  uint64_t start_ = 0;
  uint32_t npu0_ = 0, cache0_ = 0;
  int idx_ = 0, ntypes_ = 0;
  uint64_t op_cycles_[kMaxOps];
  const char* op_tag_[kMaxOps];
  const char* types_[kMaxTypes];
  uint64_t type_cycles_[kMaxTypes];
  uint32_t type_count_[kMaxTypes];
};
#define PROFILER_DECL OpProfiler g_op_profiler;  /* local: no global ctors on this runtime */
#define PROFILER_PTR (&g_op_profiler)
#else
#define PROFILER_DECL
#define PROFILER_PTR nullptr
#endif

}  // namespace

uint32_t g_tflm_max_samples = 0;   // 0 = all samples (set from the lab menu)
uint32_t g_arena_off = 0;          // arena offset inside its 4 KB aligned buffer

void tflm_run_inference(void) {
  PROFILER_DECL
  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  uint8_t* tensor_arena = tensor_arena_raw + (g_arena_off & 0xFF0u);
  printf("Tensor arena: %u bytes at %p\n", (unsigned)TENSOR_ARENA_SIZE,
         (void*)tensor_arena);
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       TENSOR_ARENA_SIZE, nullptr,
                                       PROFILER_PTR);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }
  aaml_fuse_finalize();   // fusion plan and lookup tables
  printf("NPU fusion: %u layer norms, %u attentions, %u FCs\n",
         (unsigned)g_aaml_fused_ln, (unsigned)g_aaml_fused_att,
         (unsigned)g_aaml_fused_fc);

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  size_t sample_count = model_io_sample_count();
  if (g_tflm_max_samples > 0 && sample_count > g_tflm_max_samples)
    sample_count = g_tflm_max_samples;
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

#ifdef PROFILE_OPS
    g_op_profiler.Reset();
#endif
    printf("Running inference...\n");
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
#if AAML_NPU_VERIFY
    printf("NPU verify: %u ops checked, %u mismatching\n",
           (unsigned)g_aaml_vchecks, (unsigned)g_aaml_vfails);
    g_aaml_vchecks = 0;
    g_aaml_vfails = 0;
#endif
#ifdef PROFILE_OPS
    g_op_profiler.Print(cycles);
#endif
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}