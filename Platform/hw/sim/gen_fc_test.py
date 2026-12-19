#!/usr/bin/env python3
"""Generate a random int8 FullyConnected test case for tb_npu.v.

The golden model reproduces TFLM reference_integer_ops::FullyConnected
(int8, per-tensor quantisation, double-rounding MultiplyByQuantizedMultiplier)
with exact C integer semantics.

Outputs (in --out directory):
  mem.hex     initial memory image (32-bit words, little-endian bytes)
  params.txt  X W B Y M K N in_off out_off mult shift act_min act_max has_bias w_off
  expect.hex  expected memory image (same size) after the FC
"""
import argparse
import os
import random

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def wrap32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def srdhm(a, b):
    """gemmlowp SaturatingRoundingDoublingHighMul (int32)."""
    if a == b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    v = ab + nudge
    q = abs(v) >> 31          # C '/' truncates toward zero
    return wrap32(q if v >= 0 else -q)


def rdbpot(x, e):
    """gemmlowp RoundingDivideByPOT."""
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)


def mbqm(x, mult, shift):
    ls = shift if shift > 0 else 0
    rs = 0 if shift > 0 else -shift
    return rdbpot(srdhm(wrap32(x * (1 << ls)), mult), rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--m", type=int, default=125)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--relu", action="store_true")
    ap.add_argument("--bmm", action="store_true",
                    help="BatchMatMul-like: no bias, non-zero w_off")
    ap.add_argument("--xoff", type=int, default=0, help="X byte misalignment")
    ap.add_argument("--woff-addr", type=int, default=0, help="W byte misalignment")
    ap.add_argument("--yoff", type=int, default=0, help="Y byte misalignment")
    ap.add_argument("--memwords", type=int, default=1 << 19)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    np_rng = np.random.default_rng(a.seed)
    M, K, N = a.m, a.k, a.n
    assert 1 <= M <= 128 and 1 <= K <= 2048 and 1 <= N <= 2048

    X = np_rng.integers(-128, 128, size=(M, K), dtype=np.int64)
    W = np_rng.integers(-128, 128, size=(N, K), dtype=np.int64)
    B = np_rng.integers(-(1 << 17), 1 << 17, size=N, dtype=np.int64)
    in_off = rng.randint(-127, 128)
    out_off = rng.randint(-128, 127)
    mult = rng.randint(1 << 30, INT32_MAX)
    shift = rng.choice([-14, -12, -11, -10, -9, -8, -7, 0, 1])
    if a.relu:
        amin, amax = max(-128, out_off), 127
    else:
        amin, amax = -128, 127
    has_bias = not (a.no_bias or a.bmm)
    w_off = rng.randint(-127, 128) if a.bmm else 0

    # Memory layout (byte addresses). Odd offsets exercise the 4 KB burst
    # splitting in both engines; Y starts 16 mod 32 like a TFLM arena tensor.
    def align(v, al):
        return (v + al - 1) // al * al

    x_addr = 0x0F40 + a.xoff
    w_addr = align(x_addr + M * K, 16) + 0x1F0 + a.woff_addr
    b_addr = align(w_addr + N * K, 16) + 0x30
    y_addr = align(b_addr + 4 * N, 32) + 0x0FD0 + 16 + a.yoff
    end = y_addr + M * N + 64
    assert end <= a.memwords * 4, "increase --memwords"

    mem = bytearray(np_rng.integers(0, 256, size=a.memwords * 4, dtype=np.uint8).tobytes())
    mem[x_addr:x_addr + M * K] = (X & 0xFF).astype(np.uint8).tobytes()
    mem[w_addr:w_addr + N * K] = (W & 0xFF).astype(np.uint8).tobytes()
    mem[b_addr:b_addr + 4 * N] = (B & 0xFFFFFFFF).astype("<u4").tobytes()

    # golden
    acc = (X + in_off) @ (W + w_off).T
    if has_bias:
        acc = acc + B[None, :]
    Y = np.empty((M, N), dtype=np.int64)
    for m in range(M):
        for n in range(N):
            v = mbqm(wrap32(int(acc[m, n])), mult, shift) + out_off
            Y[m, n] = min(max(v, amin), amax)

    exp = bytearray(mem)
    exp[y_addr:y_addr + M * N] = (Y & 0xFF).astype(np.uint8).tobytes()

    os.makedirs(a.out, exist_ok=True)

    def dump(path, buf):
        words = np.frombuffer(bytes(buf), dtype="<u4")
        with open(path, "w") as f:
            f.write("\n".join("%08x" % w for w in words))
            f.write("\n")

    dump(os.path.join(a.out, "mem.hex"), mem)
    dump(os.path.join(a.out, "expect.hex"), exp)
    with open(os.path.join(a.out, "params.txt"), "w") as f:
        vals = [x_addr, w_addr, b_addr, y_addr, M, K, N, in_off, out_off,
                mult, shift, amin, amax, int(has_bias), w_off]
        f.write(" ".join("%08x" % (v & 0xFFFFFFFF) for v in vals) + "\n")
    print("case M=%d K=%d N=%d in_off=%d w_off=%d out_off=%d shift=%d relu=%d bias=%d align(x,w,y)=%d,%d,%d"
          % (M, K, N, in_off, w_off, out_off, shift, int(a.relu), int(has_bias),
             x_addr % 4, w_addr % 4, y_addr % 4))


if __name__ == "__main__":
    main()
