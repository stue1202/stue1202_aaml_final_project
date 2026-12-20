#!/bin/bash
# Host-side bit-exactness tests for the TFLM kernel patches.
# Needs the third_party sources fetched by one firmware build (build/sw/src).
#   sw/host_tests/run.sh          (run from Platform/)
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)          # Platform/
R=$(cd "$P/.." && pwd)                          # repo root
B=$P/build/sw/src
O=$P/build/host_tests
mkdir -p "$O"
CXXFLAGS=(-std=c++11 -O2 -DTF_LITE_STATIC_MEMORY
  -I"$P/sw/tflm_patches" -I"$R/tflite-micro" -I"$P/sw/app"
  -I"$B/third_party/gemmlowp" -I"$B/third_party/ruy" -I"$B/third_party/flatbuffers/include")

g++ "${CXXFLAGS[@]}" "$P/sw/host_tests/lut_test.cc" \
  "$R/tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc" -o "$O/lut_test"
"$O/lut_test"

g++ "${CXXFLAGS[@]}" "$P/sw/host_tests/bmm_map_test.cc" -o "$O/bmm_map_test"
"$O/bmm_map_test"

g++ "${CXXFLAGS[@]}" -DNPU_HOST_MODEL "$P/sw/host_tests/ew_map_test.cc" \
  "$R/tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc" -o "$O/ew_map_test"
"$O/ew_map_test"

g++ "${CXXFLAGS[@]}" "$P/sw/host_tests/copy_test.cc" -o "$O/copy_test"
"$O/copy_test"

g++ "${CXXFLAGS[@]}" -DNPU_HOST_MODEL "$P/sw/host_tests/copy_test.cc" -o "$O/copy_test_npu"
"$O/copy_test_npu"

g++ "${CXXFLAGS[@]}" "$P/sw/host_tests/mean_test.cc" -o "$O/mean_test"
"$O/mean_test"
