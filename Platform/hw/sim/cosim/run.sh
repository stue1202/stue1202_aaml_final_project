#!/bin/bash
# Whole-model co-simulation: every public test case and some random inputs,
# each with one encoder layer (and all LN / softmax / copy runs) on the RTL.
#   cosim/run.sh [workdir] [rtl dir]
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=$(realpath -m "${1:-$D/../../../build/cosim}")
bash "$D/build.sh" "$W" "${@:2}"
cd "$W"
for i in 0 1 2 3 4 5 6 7; do ./cosim_ref . $i > /dev/null & done; wait
for i in 0 1 2 3 4 5 6 7; do
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do wait -n; done
  ./cosim_dut . $i $((17 + 42 * i)) $((58 + 42 * i)) > dut_$i.log 2>&1 &
done
wait
tail -qn2 dut_?.log
[ "$(grep -l '^PASS' dut_?.log | wc -l)" = 8 ]
