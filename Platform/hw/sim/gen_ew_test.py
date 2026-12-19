#!/usr/bin/env python3
"""Generate a random elementwise test case for the NPU's ew_unit (tb_npu.cpp).

Golden model = TFLM int8 kernels with exact C integer semantics:
  ADD    reference_integer_ops::AddFunc
  SUB    reference_ops::SubElementwise / BroadcastQuantSubSlow
  MUL    reference_integer_ops::MulElementwise
  SQDIFF squared_difference.cc SquaredDifference
  ROWSUM int32 sum over the last axis (first stage of int8 MEAN)

Outputs (in --out): mem.hex, expect.hex, ew_params.txt
  ew_params.txt: A B Y R D ctrl o1 o2 ls m1 sh1 m2 sh2 mo sho oo amin amax
"""
import argparse
import os
import random

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
OPS = {"add": 0, "sub": 1, "mul": 2, "sqd": 3, "sum": 4}
MODES = {"full": 0, "row": 1, "col": 2, "scalar": 3}


def wrap32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def srdhm(a, b):
    if a == b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    v = ab + ((1 << 30) if ab >= 0 else (1 - (1 << 30)))
    q = abs(v) >> 31
    return wrap32(q if v >= 0 else -q)


def rdbpot(x, e):
    mask = (1 << e) - 1
    return (x >> e) + (1 if (x & mask) > ((mask >> 1) + (1 if x < 0 else 0)) else 0)


def mbqm(x, m, s):
    ls = s if s > 0 else 0
    rs = 0 if s > 0 else -s
    return rdbpot(srdhm(wrap32(x * (1 << ls)), m), rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--op", choices=OPS, default="add")
    ap.add_argument("--ma", choices=MODES, default="full")
    ap.add_argument("--mb", choices=MODES, default="full")
    ap.add_argument("--rows", type=int, default=125)
    ap.add_argument("--cols", type=int, default=512)
    ap.add_argument("--aoff", type=int, default=0)
    ap.add_argument("--boff", type=int, default=0)
    ap.add_argument("--yoff", type=int, default=0)
    ap.add_argument("--memwords", type=int, default=1 << 21)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    R, D, op = a.rows, a.cols, a.op
    ma = MODES[a.ma]
    mb = MODES["full"] if op == "sum" else MODES[a.mb]

    def vlen(md):
        return {0: R * D, 1: R, 2: D, 3: 1}[md]

    A = nrng.integers(-128, 128, size=vlen(ma)).astype(np.int64)
    B = nrng.integers(-128, 128, size=vlen(mb)).astype(np.int64)

    o1, o2 = rng.randint(-127, 128), rng.randint(-127, 128)
    oo = rng.randint(-128, 127)
    if op in ("add", "sub"):
        ls = 20
        m1, m2 = rng.randint(1 << 30, INT32_MAX), rng.randint(1 << 30, INT32_MAX)
        sh1, sh2 = rng.randint(-3, 0), rng.randint(-3, 0)
        mo, sho = rng.randint(1 << 30, INT32_MAX), rng.randint(-22, -16)
    elif op == "sqd":
        ls = 7
        m1, m2 = rng.randint(1 << 30, INT32_MAX), rng.randint(1 << 30, INT32_MAX)
        sh1, sh2 = rng.randint(-3, 0), rng.randint(-3, 0)
        mo, sho = rng.randint(1 << 30, INT32_MAX), rng.randint(-24, -14)
    else:
        ls, m1, m2, sh1, sh2 = 0, 0, 0, 0, 0
        mo, sho = rng.randint(1 << 30, INT32_MAX), rng.randint(-12, 0)
    amin, amax = (max(-128, oo), 127) if rng.random() < 0.3 else (-128, 127)

    def stoe(x, m, s):          # MultiplyByQuantizedMultiplierSmallerThanOneExp
        return rdbpot(srdhm(x, m), -s)

    def elem(x, y):
        if op == "mul":
            r = mbqm(wrap32((x + o1) * (y + o2)), mo, sho)
        else:
            s1 = stoe(wrap32((x + o1) * (1 << ls)), m1, sh1)
            s2 = stoe(wrap32((y + o2) * (1 << ls)), m2, sh2)
            if op == "add":
                raw = s1 + s2
            elif op == "sub":
                raw = s1 - s2
            else:
                d = s1 - s2
                raw = wrap32(d * d)
            r = stoe(wrap32(raw), mo, sho)
        return min(max(r + oo, amin), amax)

    def at(V, md, r, c):
        return int(V[{0: r * D + c, 1: r, 2: c, 3: 0}[md]])

    def align(v, al):
        return (v + al - 1) // al * al

    a_addr = 0x1000 + a.aoff
    b_addr = align(a_addr + len(A), 16) + 0x230 + a.boff
    y_addr = align(b_addr + len(B), 32) + 0x0FD0 + 16 + a.yoff
    if op == "sum":
        y_addr = align(y_addr, 4)
    ysz = 4 * R if op == "sum" else R * D
    assert y_addr + ysz + 64 <= a.memwords * 4, "increase --memwords"

    mem = bytearray(nrng.integers(0, 256, size=a.memwords * 4, dtype=np.uint8).tobytes())
    mem[a_addr:a_addr + len(A)] = (A & 0xFF).astype(np.uint8).tobytes()
    mem[b_addr:b_addr + len(B)] = (B & 0xFF).astype(np.uint8).tobytes()
    exp = bytearray(mem)
    if op == "sum":
        sums = A.reshape(R, D).sum(axis=1)
        exp[y_addr:y_addr + 4 * R] = (sums & 0xFFFFFFFF).astype("<u4").tobytes()
    else:
        Y = np.empty(R * D, dtype=np.int64)
        for r in range(R):
            for c in range(D):
                Y[r * D + c] = elem(at(A, ma, r, c), at(B, mb, r, c))
        exp[y_addr:y_addr + R * D] = (Y & 0xFF).astype(np.uint8).tobytes()

    os.makedirs(a.out, exist_ok=True)

    def dump(path, buf):
        words = np.frombuffer(bytes(buf), dtype="<u4")
        with open(path, "w") as f:
            f.write("\n".join("%08x" % w for w in words) + "\n")

    dump(os.path.join(a.out, "mem.hex"), mem)
    dump(os.path.join(a.out, "expect.hex"), exp)
    ctrl = OPS[op] | (ma << 4) | (mb << 8)
    vals = [a_addr, b_addr, y_addr, R, D, ctrl, o1, o2, ls, m1, sh1, m2, sh2,
            mo, sho, oo, amin, amax]
    with open(os.path.join(a.out, "ew_params.txt"), "w") as f:
        f.write(" ".join("%08x" % (v & 0xFFFFFFFF) for v in vals) + "\n")
    print("ew %s R=%d D=%d a=%s b=%s align(a,b,y)=%d,%d,%d"
          % (op, R, D, a.ma, "full" if op == "sum" else a.mb,
             a_addr % 4, b_addr % 4, y_addr % 4))


if __name__ == "__main__":
    main()
