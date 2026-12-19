#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_AAML_LUT_BROADCAST_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_AAML_LUT_BROADCAST_H_

// AAML final project: table-driven fast paths for int8 binary broadcast ops.
//
// When one operand of an int8 binary op takes only a few distinct values
// (a scalar, or a short vector broadcast along the last dimension such as the
// BERT attention mask), the output depends only on the int8 value of the other
// operand.  We therefore evaluate the op's own element function once for each
// of the 256 possible int8 inputs and look results up.  Because every table
// entry comes from the exact same element function, the result is bit-exact
// with the reference loop.

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace reference_integer_ops {

// f(a, b) must compute output = op(input1 = a, input2 = b) exactly as the
// reference kernel does.  Returns false if the shapes are not handled.
template <typename F>
inline bool AamlBroadcastLut(const RuntimeShape& s1, const int8_t* d1,
                             const RuntimeShape& s2, const int8_t* d2,
                             const RuntimeShape& so, int8_t* out, F f) {
  const int n1 = s1.FlatSize();
  const int n2 = s2.FlatSize();
  const int no = so.FlatSize();
  if (no < 512) return false;  // table build would not pay off

  int8_t tbl[256];

  // (a) input2 is a scalar
  if (n2 == 1 && n1 == no) {
    for (int v = -128; v < 128; ++v) tbl[v + 128] = f((int8_t)v, d2[0]);
    for (int i = 0; i < no; ++i) out[i] = tbl[d1[i] + 128];
    return true;
  }
  // (b) input1 is a scalar
  if (n1 == 1 && n2 == no) {
    for (int v = -128; v < 128; ++v) tbl[v + 128] = f(d1[0], (int8_t)v);
    for (int i = 0; i < no; ++i) out[i] = tbl[d2[i] + 128];
    return true;
  }

  // (c) one operand is a [1,...,1,D] vector broadcast along the last dim
  const int dc = so.DimensionsCount();
  if (dc < 1) return false;
  const int D = so.Dims(dc - 1);
  const bool v2 = (n1 == no && n2 == D && s2.DimensionsCount() >= 1 &&
                   s2.Dims(s2.DimensionsCount() - 1) == D);
  const bool v1 = (n2 == no && n1 == D && s1.DimensionsCount() >= 1 &&
                   s1.Dims(s1.DimensionsCount() - 1) == D);
  if (!v2 && !v1) return false;
  const int8_t* full = v2 ? d1 : d2;
  const int8_t* vec = v2 ? d2 : d1;

  // one table per distinct vector value (up to kMaxTables); others computed
  // directly with f().
  const int kMaxTables = 4;
  int8_t tabs[kMaxTables][256];
  int8_t key[kMaxTables];
  int ntab = 0;
  if (D > 256) return false;
  int8_t slot_of[256];  // index into tabs for each vector element, -1 = direct
  for (int c = 0; c < D; ++c) {
    int s = -1;
    for (int t = 0; t < ntab; ++t)
      if (key[t] == vec[c]) { s = t; break; }
    if (s < 0 && ntab < kMaxTables) {
      s = ntab++;
      key[s] = vec[c];
      for (int v = -128; v < 128; ++v)
        tabs[s][v + 128] = v2 ? f((int8_t)v, vec[c]) : f(vec[c], (int8_t)v);
    }
    slot_of[c] = (int8_t)s;
  }
  const int rows = no / D;
  for (int r = 0; r < rows; ++r) {
    const int8_t* in = full + r * D;
    int8_t* o = out + r * D;
    for (int c = 0; c < D; ++c) {
      const int s = slot_of[c];
      o[c] = (s >= 0) ? tabs[s][in[c] + 128]
                      : (v2 ? f(in[c], vec[c]) : f(vec[c], in[c]));
    }
  }
  return true;
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_AAML_LUT_BROADCAST_H_
