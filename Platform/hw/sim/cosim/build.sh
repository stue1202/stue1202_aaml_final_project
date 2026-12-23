#!/bin/bash
# Builds the whole-model co-simulation.  build.sh <workdir> [rtl dir]
# Needs the prepared TFLM tree of one firmware build (build/sw).
set -euo pipefail
P=$(cd "$(dirname "$0")/../../.." && pwd)
R=$(cd "$P/.." && pwd)
W=${1:-$P/build/cosim}
RTL=${2:-$P/hw/srcs}
mkdir -p "$W"
FL="-std=c++11 -O2 -mavx2 -w -fpermissive -fno-exceptions -fno-rtti -fno-access-control -DTF_LITE_STATIC_MEMORY -fno-pie -fcf-protection=none -ffp-contract=off"
tree() {  # merge stock TFLM + patches into $W/<name>/src (updates only what changed)
  local d=$W/$1/src b=$W/$1/base
  mkdir -p "$d" "$b"
  rsync -a "$P/build/sw/src/third_party" "$d/"
  rsync -a "$R/tflite-micro/tensorflow" "$b/"
  if [ "$1" = ref ]; then
    [ -d "$W/ref/patch" ] || { mkdir -p "$W/ref/patch"; git -C "$R" archive 2bebea9 Platform/sw/tflm_patches | tar x -C "$W/ref/patch" --strip-components=3; }
    rsync -a "$W/ref/patch/" "$b/"
  else
    rsync -a "$P/sw/tflm_patches/" "$b/"
  fi
  rsync -rc "$b/tensorflow" "$d/"
}
objs() {  # name extra-flags extra-srcs...
  local n=$1 x=$2; shift 2
  local d=$W/$n
  cat > "$d/Makefile" <<M
FL = $FL $x -I$d/src -I$d/src/third_party/flatbuffers/include -I$d/src/third_party/gemmlowp -I$d/src/third_party/ruy -I$P/build/sw/generated -I$P/sw/models -I$P/sw/app -I$P/sw/project
SRC := \$(shell find $d/src/tensorflow \( -name '*.cc' -o -name '*.c' \) | grep -vE '_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|/python/|/testing/|/benchmarks/|fft2d|debug_log.cc|/signal/|all_ops_resolver.cc|/cmsis|/xtensa|/ceva|test_helper|/models/|audio_spectrogram|mfcc') $*
OBJ := \$(patsubst /%,$d/obj/%.o,\$(SRC))
$d/lib.a: \$(OBJ)
	ar rcs \$@ \$(OBJ)
$d/obj/%.cc.o: /%.cc
	@mkdir -p \$(dir \$@) && g++ \$(FL) -MMD -MP -c \$< -o \$@
$d/obj/%.c.o: /%.c
	@mkdir -p \$(dir \$@) && gcc -O1 -w -fno-pie -I$P/build/sw/generated -c \$< -o \$@
-include \$(OBJ:.o=.d)
M
  make -s -j6 -f "$d/Makefile"
}
(tree ref; objs ref "-DCOSIM_REF") & ref_pid=$!
tree dut; objs dut "-DNPU_HOST_MODEL" "$P/sw/project/aaml_fuse.cc" "$P/sw/project/tflm_ops.cc" "$P/sw/app/npu_fc.cc"
wait $ref_pid
[ "$W/model.o" -nt "$P/build/sw/model_data.c" ] || gcc -O0 -fno-pie -I"$P/build/sw/generated" -c "$P/build/sw/model_data.c" -o "$W/model.o"
inc() { echo "-I$W/$1/src -I$W/$1/src/third_party/flatbuffers/include -I$W/$1/src/third_party/gemmlowp -I$W/$1/src/third_party/ruy -I$P/build/sw/generated -I$P/sw/models -I$P/sw/app -I$P/sw/project"; }
g++ $FL -DCOSIM_REF $(inc ref) "$P/hw/sim/cosim/cosim_main.cpp" "$W/ref/lib.a" "$W/model.o" -no-pie -lm -o "$W/cosim_ref"
# the Verilator makefile does not track lib.a / model.o: always relink
rm -f "${W:?}/cosim_dut"
verilator --cc --exe --build -j 8 -O3 --x-assign fast -Wno-fatal -Wno-WIDTH --top-module NPU "$RTL"/*.v \
  "$P/hw/sim/cosim/cosim_main.cpp" "$W/dut/lib.a" "$W/model.o" -Mdir "$W/vobj" -o ../cosim_dut \
  -CFLAGS "${FL/-fno-rtti/} -DNPU_HOST_MODEL $(inc dut)" -LDFLAGS "-no-pie" > "$W/verilator.log" 2>&1 || { grep -m30 -iE "error|undefined" "$W/verilator.log"; exit 1; }
