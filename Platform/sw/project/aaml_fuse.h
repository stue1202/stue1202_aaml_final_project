#ifndef PLATFORM_SW_PROJECT_AAML_FUSE_H_
#define PLATFORM_SW_PROJECT_AAML_FUSE_H_

// Graph-level fusion for the BERT accelerator.
//
// tflm_register_project_ops() registers every kernel through a thin wrapper:
// Prepare records the operator (tensor indices, quantisation, constants) and
// Eval consults a plan. Two patterns are replaced by NPU macro operations:
//
//  * residual ADD + LayerNorm (11 ops)            -> one ln_unit run
//  * self attention (3 FC, reshape/transpose, 2 BATCH_MATMUL, mask, softmax;
//    17 ops)                                      -> matmul array + sm_unit
//
// The macro runs at the last operator of its pattern; the other operators
// become no-ops (their intermediate tensors are never materialised). All
// macros are bit-exact with the reference kernels. Anything that does not
// match runs the normal kernel.

#include "tensorflow/lite/c/common.h"
#include "tflm_ops.h"

enum AamlOp { kAamlAdd = 0, kAamlSub, kAamlMul, kAamlSqDiff, kAamlMean,
              kAamlRsqrt, kAamlFc, kAamlReshape, kAamlTranspose, kAamlBmm,
              kAamlSoftmax, kAamlGather, kAamlTanh, kAamlSlice, kAamlCast,
              kAamlQuantize, kAamlDequantize, kAamlNumOps };

TfLiteRegistration aaml_wrap(int op, const TfLiteRegistration& orig);

// Builds the plan and the constant tables. Called once after
// AllocateTensors() and before the inputs are written (it may use the arena as
// scratch), or by the first Eval if the application does not.
void aaml_fuse_finalize(void);

// Rows of the operator's output that were written: 0 = folded into a macro,
// 1 = only the first row is needed (constant attention, [CLS] tail), -1 = all
int aaml_op_valid_rows(const TfLiteNode* node);

extern uint32_t g_aaml_fused_ln, g_aaml_fused_att, g_aaml_fused_fc;
extern bool g_aaml_fuse_enable;

#endif  // PLATFORM_SW_PROJECT_AAML_FUSE_H_
