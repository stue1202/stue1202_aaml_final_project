#ifndef PLATFORM_SW_APP_NPU_DEBUG_CONFIG_H_
#define PLATFORM_SW_APP_NPU_DEBUG_CONFIG_H_
// 1: every NPU-offloaded op is re-run with the TFLM reference code and the
//    two results are compared byte by byte (mismatches are printed and the
//    reference result is kept). Debug only: much slower.
#if defined(__riscv)
#define AAML_NPU_VERIFY 0
#else
#define AAML_NPU_VERIFY 0
#endif
// FC was already verified on the board; its reference takes ~47G cycles.
#define AAML_NPU_VERIFY_FC 0
#endif  // PLATFORM_SW_APP_NPU_DEBUG_CONFIG_H_
