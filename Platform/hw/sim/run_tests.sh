#!/bin/bash
# Build the Verilator testbench and run the NPU FC regression.
#   sim/run_tests.sh [workdir]      (run from Platform/hw)
set -euo pipefail
H=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$H/../build/sim}
mkdir -p "$W"
verilator --cc --exe --build -O2 -Wno-fatal -Wno-WIDTH --top-module NPU \
  "$H/srcs/NPU.v" "$H/srcs/fc_pe.v" "$H/srcs/fc_requant.v" "$H/srcs/ew_unit.v" "$H/srcs/cp_unit.v" "$H/sim/tb_npu.cpp" \
  -Mdir "$W/obj" -o Vtb -CFLAGS -O2 > "$W/build.log" 2>&1 || { cat "$W/build.log"; exit 1; }

# "seed M K N extra-args"
CASES=(
  "1 5 16 8"
  "2 1 4 4"
  "3 128 64 64 --relu"
  "4 7 8 68 --no-bias"
  "5 33 132 132"
  "6 125 128 200 --relu"
  "7 64 2048 16"
  "8 1 512 512"
  "9 125 512 512"
  "10 125 512 2048 --relu"
  "11 125 2048 512"
  "12 128 2048 2048 --no-bias"
  # BatchMatMul-like (non-zero w_off, no bias) and misaligned operands
  "13 125 64 125 --bmm --yoff 1"
  "14 125 125 64 --bmm --xoff 1"
  "15 125 125 64 --bmm --xoff 3 --woff-addr 2 --yoff 2"
  "16 1 1 1 --bmm --yoff 3"
  "17 3 5 7 --xoff 2 --woff-addr 1 --yoff 3"
  "18 128 2047 63 --bmm --xoff 1 --woff-addr 3 --yoff 1"
  "19 125 64 125 --bmm --xoff 2 --woff-addr 1 --yoff 3"
  "20 17 9 130 --relu --xoff 3 --woff-addr 2 --yoff 1"
  "21 64 3 200 --bmm --xoff 1 --woff-addr 1 --yoff 2"
  "22 125 2 5 --bmm --xoff 3 --woff-addr 3 --yoff 3"
  # pair mode (K % 4 == 0) edge cases: odd N, K = 4, max K, tile boundaries
  "23 125 4 1 --bmm --yoff 1"
  "24 128 2048 3 --xoff 1 --woff-addr 2"
  "25 125 4 129 --relu --woff-addr 1 --yoff 2"
  "26 1 2048 2048 --bmm"
  "27 125 64 127 --bmm --xoff 3 --woff-addr 3 --yoff 1"
)
fail=0
for c in "${CASES[@]}"; do
  set -- $c
  seed=$1; m=$2; k=$3; n=$4; shift 4
  d="$W/case_$seed"
  python3 -I "$H/sim/gen_fc_test.py" --seed "$seed" --m "$m" --k "$k" --n "$n" "$@" \
    --memwords $((1 << 21)) --out "$d" > "$d.gen.log"
  if "$W/obj/Vtb" "$d" "$seed" > "$d.log" 2>&1; then
    echo "[ok]   $(cat "$d.gen.log")  ->  $(tail -1 "$d.log")"
  else
    echo "[FAIL] $(cat "$d.gen.log")"; tail -5 "$d.log"; fail=1
  fi
  rm -f "$d/mem.hex" "$d/expect.hex"
done

# elementwise unit: "seed op mode_a mode_b R D extra-args"
EW_CASES=(
  "101 add full full 125 512"
  "102 add full row 125 512"
  "103 add full col 1000 125 --aoff 1 --boff 2 --yoff 3"
  "104 add scalar full 1000 125 --aoff 3 --yoff 1"
  "105 sub col full 125 512 --boff 1 --yoff 2"
  "106 sub full full 33 77 --aoff 2 --boff 1 --yoff 1"
  "107 mul row col 125 512"
  "108 mul row full 125 512 --aoff 1 --boff 3"
  "109 mul full full 125 512 --yoff 2"
  "110 mul full scalar 1000 125 --aoff 1 --yoff 3"
  "111 sqd full row 125 512"
  "112 sqd full row 7 2048 --aoff 3 --boff 1 --yoff 1"
  "113 sum full full 125 512"
  "114 sum full full 9 2047 --aoff 1"
  "115 add row col 3 5 --aoff 1 --boff 2 --yoff 3"
  "116 sub full scalar 130 1 --yoff 1"
  "117 sm1 full full 1000 125"
  "118 sm1 full full 13 77 --aoff 3"
  "119 sm2 full full 1000 125 --yoff 1"
  "120 sm2 full full 9 300 --aoff 2 --yoff 3"
  "121 sm2 full full 1024 64 --aoff 1"
  # transposed A (BMM V transpose: R = head dim, D = source-row chunk)
  "122 mul full scalar 64 63 --trn --identity --ystride 125"
  "123 mul full scalar 64 62 --trn --identity --ystride 125 --aoff 0 --yoff 3"
  "124 mul full scalar 7 5 --trn --identity --ystride 9 --aoff 2 --boff 1 --yoff 1"
  "125 mul full scalar 33 31 --trn --aoff 1 --yoff 2"
  "126 add full full 20 30 --ystride 37 --yoff 1"
  "127 mul full scalar 2 2045 --trn --identity --aoff 3"
)
for c in "${EW_CASES[@]}"; do
  set -- $c
  seed=$1; op=$2; ma=$3; mb=$4; r=$5; dd=$6; shift 6
  d="$W/ew_$seed"
  python3 -I "$H/sim/gen_ew_test.py" --seed "$seed" --op "$op" --ma "$ma" --mb "$mb" \
    --rows "$r" --cols "$dd" "$@" --memwords $((1 << 21)) --out "$d" > "$d.gen.log"
  if "$W/obj/Vtb" "$d" "$seed" > "$d.log" 2>&1; then
    echo "[ok]   $(cat "$d.gen.log")  ->  $(tail -1 "$d.log")"
  else
    echo "[FAIL] $(cat "$d.gen.log")"; tail -5 "$d.log"; fail=1
  fi
  rm -f "$d/mem.hex" "$d/expect.hex"
done
# copy unit: "seed generator-args"
CP_CASES=(
  "201 --transpose 125 8 64"
  "202 --transpose 8 125 64"
  "203 --flat 16384"
  "204 --flat 1 --src 4092 --dst 8188"
  "205 --raw 3 5 7 64 12 4000 100 --src 4084 --dst 1048572"
  "206 --raw 1100 2 1 8192 4400 0 0 --src 4 --dst 1048576"
  "207 --transpose 125 4 4 --src 4088"
  "208 --raw 64 3 2 4096 256 12288 768 --src 3840 --dst 1052416"
)
for c in "${CP_CASES[@]}"; do
  set -- $c
  seed=$1; shift 1
  d="$W/cp_$seed"
  python3 -I "$H/sim/gen_cp_test.py" --seed "$seed" "$@" --memwords $((1 << 21)) --out "$d" > "$d.gen.log"
  if "$W/obj/Vtb" "$d" "$seed" > "$d.log" 2>&1; then
    echo "[ok]   $(cat "$d.gen.log")  ->  $(tail -1 "$d.log")"
  else
    echo "[FAIL] $(cat "$d.gen.log")"; tail -5 "$d.log"; fail=1
  fi
  rm -f "$d/mem.hex" "$d/expect.hex"
done
exit $fail
