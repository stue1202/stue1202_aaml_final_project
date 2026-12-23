#!/bin/bash
# Build the Verilator testbench and run the matmul / copy unit regression.
#   sim/run_tests.sh [workdir]      (run from Platform/hw)
set -euo pipefail
H=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$H/../build/sim}
mkdir -p "$W"
RTL=${RTL:-$H/srcs}
verilator --cc --exe --build -j 8 -O2 -Wno-fatal -Wno-WIDTH --top-module NPU \
  "$RTL"/*.v "$H/sim/tb_npu.cpp" \
  -Mdir "$W/obj" -o Vtb -CFLAGS -O2 > "$W/build.log" 2>&1 || { cat "$W/build.log"; exit 1; }

# run_case <name> <seed> <generator> <args...>   (cases run in parallel)
run_case() {
  local d="$W/$1" seed=$2 gen=$3; shift 3
  python3 -I "$H/sim/$gen" --seed "$seed" "$@" --memwords $((1 << 21)) --out "$d" > "$d.gen.log"
  if "$W/obj/Vtb" "$d" "$seed" > "$d.log" 2>&1; then
    echo "[ok]   $(cat "$d.gen.log")  ->  $(tail -1 "$d.log")"
  else
    echo "[FAIL] $(cat "$d.gen.log")"; tail -5 "$d.log"; touch "$W/failed"
  fi
  rm -f "$d/mem.hex" "$d/expect.hex"
}
throttle() { while [ "$(jobs -rp | wc -l)" -ge 6 ]; do wait -n; done; }
rm -f "$W/failed"

# matrix multiply (K % 4 == 0; N % 4 == 0 unless M = 1): "seed M K N extra-args"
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
  "12 4 2048 2048 --no-bias"
  # BatchMatMul-like (non-zero w_off, no bias)
  "13 125 64 128 --bmm"
  "14 125 128 64 --bmm"
  "15 128 4 256 --bmm"
  # pass / tile boundaries, odd N, minimum gap between passes
  "16 1 4 1 --bmm"
  "17 1 512 2"
  "18 1 4 127 --bmm"
  "19 1 8 2047 --bmm"
  "20 2 4 64 --bmm"
  "21 3 4 132 --relu"
  "22 128 256 4 --bmm"
  "23 127 252 60 --relu"
  "24 125 248 68"
  "25 64 128 2048 --bmm"
  "26 1 2048 2048 --bmm"
)
for c in "${CASES[@]}"; do
  set -- $c
  seed=$1; m=$2; k=$3; n=$4; shift 4
  throttle; run_case "case_$seed" "$seed" gen_fc_test.py --m "$m" --k "$k" --n "$n" "$@" &
done
wait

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
  throttle; run_case "cp_$seed" "$seed" gen_cp_test.py "$@" &
done
wait
# feed-forward pairs with zero-column skipping: limits of the grouped weight
# read (1024 live columns), of the bank space for X (1532) and of K (512)
PAIR_CASES=(
  "301 --m 125 --k 64 --n 64 --live 0"
  "302 --m 5 --k 16 --n 32 --live 1"
  "303 --m 125 --k 512 --n 64 --live 1024"
  "304 --m 125 --k 64 --n 64 --live 1025"
  "305 --m 3 --k 32 --n 64 --live 1532"
  "306 --m 3 --k 32 --n 64 --live 1533"
  "307 --m 2 --k 32 --n 32 --live 2048"
  "308 --m 1 --k 512 --n 512 --live 200"
  "309 --m 1 --k 64 --n 64 --live 1100"
  "310 --m 1 --k 64 --n 64 --live 0"
  "311 --m 128 --k 128 --n 96 --live 333"
  "312 --m 7 --k 516 --n 64 --live 500"
  "313 --m 4 --k 64 --mid 256 --n 64 --live 100"
  "314 --m 33 --k 16 --mid 1028 --n 160 --live 515"
  "315 --m 3 --k 8 --mid 100 --n 32 --live 37"
  "316 --m 125 --k 64 --n 64 --live 1024 --runs"
  "317 --m 9 --k 32 --n 128 --live 130 --runs"
  "318 --m 1 --k 4 --mid 4 --n 32 --live 1"
  "319 --m 126 --k 32 --n 512 --live 5"
  "320 --m 64 --k 512 --n 512 --live 701"
)
for c in "${PAIR_CASES[@]}"; do
  set -- $c
  seed=$1; shift 1
  throttle; run_case "pair_$seed" "$seed" gen_pair_test.py "$@" &
done
wait
# ln_unit / sm_unit and the strided / transposed matmul outputs are checked
# with the real model by sim/cosim (see cosim/run.sh)
[ ! -e "$W/failed" ]
