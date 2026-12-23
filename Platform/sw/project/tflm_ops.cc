#include "tflm_ops.h"

#include "aaml_fuse.h"

// Every operator is registered through aaml_wrap() so the fusion planner sees
// the whole graph (see aaml_fuse.h).
void tflm_register_project_ops(ProjectOpResolver* resolver) {
    using namespace tflite;
    resolver->AddWrapped(BuiltinOperator_ADD, aaml_wrap(kAamlAdd, Register_ADD()), ParseAdd);
    resolver->AddWrapped(BuiltinOperator_BATCH_MATMUL, aaml_wrap(kAamlBmm, Register_BATCH_MATMUL()), ParseBatchMatMul);
    resolver->AddWrapped(BuiltinOperator_CAST, aaml_wrap(kAamlCast, Register_CAST()), ParseCast);
    resolver->AddWrapped(BuiltinOperator_DEQUANTIZE, aaml_wrap(kAamlDequantize, Register_DEQUANTIZE()), ParseDequantize);
    resolver->AddWrapped(BuiltinOperator_FULLY_CONNECTED, aaml_wrap(kAamlFc, Register_FULLY_CONNECTED()), ParseFullyConnected);
    resolver->AddWrapped(BuiltinOperator_GATHER, aaml_wrap(kAamlGather, Register_GATHER()), ParseGather);
    resolver->AddWrapped(BuiltinOperator_MEAN, aaml_wrap(kAamlMean, Register_MEAN()), ParseReducer);
    resolver->AddWrapped(BuiltinOperator_MUL, aaml_wrap(kAamlMul, Register_MUL()), ParseMul);
    resolver->AddWrapped(BuiltinOperator_QUANTIZE, aaml_wrap(kAamlQuantize, Register_QUANTIZE()), ParseQuantize);
    resolver->AddWrapped(BuiltinOperator_RESHAPE, aaml_wrap(kAamlReshape, ops::micro::Register_RESHAPE()), ParseReshape);
    resolver->AddWrapped(BuiltinOperator_RSQRT, aaml_wrap(kAamlRsqrt, ops::micro::Register_RSQRT()), ParseRsqrt);
    resolver->AddWrapped(BuiltinOperator_SOFTMAX, aaml_wrap(kAamlSoftmax, Register_SOFTMAX()), ParseSoftmax);
    resolver->AddWrapped(BuiltinOperator_SQUARED_DIFFERENCE, aaml_wrap(kAamlSqDiff, Register_SQUARED_DIFFERENCE()), ParseSquaredDifference);
    resolver->AddWrapped(BuiltinOperator_STRIDED_SLICE, aaml_wrap(kAamlSlice, ops::micro::Register_STRIDED_SLICE()), ParseStridedSlice);
    resolver->AddWrapped(BuiltinOperator_SUB, aaml_wrap(kAamlSub, Register_SUB()), ParseSub);
    resolver->AddWrapped(BuiltinOperator_TANH, aaml_wrap(kAamlTanh, ops::micro::Register_TANH()), ParseTanh);
    resolver->AddWrapped(BuiltinOperator_TRANSPOSE, aaml_wrap(kAamlTranspose, Register_TRANSPOSE()), ParseTranspose);
    resolver->AddRelu();
}
