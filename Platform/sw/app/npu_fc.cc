#include "npu_fc.h"

uint32_t g_npu_fc_calls = 0;
uint32_t g_npu_use_fence = 1;
uint32_t g_npu_fc_last_cycles = 0;
uint32_t g_npu_busy_total = 0;
uint32_t g_npu_cache_total = 0;
uint32_t g_aaml_dbg[8] = {0, 0, 0, 0, 0, 0, 0, 0};

#if AAML_NPU_VERIFY
int8_t g_aaml_vbuf[262144];
uint32_t g_aaml_vchecks = 0, g_aaml_vfails = 0;
uint32_t g_aaml_vmask = 0;      // set from the lab menu
#endif
