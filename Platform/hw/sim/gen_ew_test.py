#!/usr/bin/env python3
"""Generate a random elementwise test case for the NPU's ew_unit (tb_npu.cpp).

Golden model = TFLM int8 kernels with exact C integer semantics:
  ADD    reference_integer_ops::AddFunc
  SUB    reference_ops::SubElementwise / BroadcastQuantSubSlow
  MUL    reference_integer_ops::MulElementwise
  SQDIFF squared_difference.cc SquaredDifference
  ROWSUM int32 sum over the last axis (first stage of int8 MEAN)
  SM1    softmax pass 1: per row {sum_c T[max - a], max}
  SM2    softmax pass 2: clamp(MBQM(E[max_r - a], scale_r, -exp_r) - 128)

Outputs (in --out): mem.hex, expect.hex, ew_params.txt
  ew_params.txt: A B Y R D ctrl o1 o2 ls m1 sh1 m2 sh2 mo sho oo amin amax
"""
import argparse
import os
import random

import numpy as np

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
OPS = {"add": 0, "sub": 1, "mul": 2, "sqd": 3, "sum": 4, "sm1": 5, "sm2": 6}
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
    ap.add_argument("--trn", action="store_true", help="A read transposed (A[c*R+r])")
    ap.add_argument("--ystride", type=int, default=0, help="output row stride (0: D)")
    ap.add_argument("--identity", action="store_true",
                    help="mul by a scalar 1 with identity requant (copy / transpose)")
    ap.add_argument("--memwords", type=int, default=1 << 21)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    R, D, op = a.rows, a.cols, a.op
    ma = MODES[a.ma]
    if op in ("sum", "sm1", "sm2"):
        ma = MODES["full"]
    mb = MODES["full"] if op in ("sum", "sm1", "sm2") else MODES[a.mb]

    def vlen(md):
        return {0: R * D, 1: R, 2: D, 3: 1}[md]

    A = nrng.integers(-128, 128, size=vlen(ma)).astype(np.int64)
    B = nrng.integers(-128, 128, size=vlen(mb)).astype(np.int64)
    if a.identity:
        assert op == "mul" and mb == MODES["scalar"]
        B[:] = 1
    if op in ("sm1", "sm2"):
        # rows with a narrow value range, like attention logits
        lo = nrng.integers(-128, 100, size=R)
        span = nrng.integers(1, 120, size=R)
        A = np.concatenate([nrng.integers(lo[r], min(127, lo[r] + span[r]) + 1, size=D)
                            for r in range(R)]).astype(np.int64)
        rowmax = A.reshape(R, D).max(axis=1)
    if op == "sm1":
        T = nrng.integers(0, 1 << 20, size=256).astype(np.int64)
        T[nrng.integers(100, 256):] = 0        # entries past diff_min are zero
        Bbytes = (T & 0xFFFFFFFF).astype("<u4").tobytes()
    elif op == "sm2":
        E = nrng.integers(0, 1 << 31, size=256).astype(np.int64)
        E[nrng.integers(100, 256):] = 0
        scale = nrng.integers(1 << 30, (1 << 31) - 1, size=R).astype(np.int64)
        expo = nrng.integers(23, 31, size=R).astype(np.int64)
        prm = np.empty(2 * R, dtype=np.int64)
        prm[0::2] = scale
        prm[1::2] = ((rowmax & 0xFF) << 8) | expo
        Bbytes = (np.concatenate([E, prm]) & 0xFFFFFFFF).astype("<u4").tobytes()
    else:
        Bbytes = (B & 0xFF).astype(np.uint8).tobytes()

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
    if a.identity:
        o1, o2, oo, mo, sho, amin, amax = 0, 0, 0, 1 << 30, 1, -128, 127
    if op == "sm2":
        oo, amin, amax = -128, -128, 127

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

    def at(V, md, r, c, trn=False):
        if trn:
            return int(V[c * R + r])
        return int(V[{0: r * D + c, 1: r, 2: c, 3: 0}[md]])

    ys = a.ystride if a.ystride else D

    def align(v, al):
        return (v + al - 1) // al * al

    a_addr = 0x1000 + a.aoff
    b_addr = align(a_addr + len(A), 16) + 0x230 + a.boff
    if op in ("sm1", "sm2"):
        b_addr = align(b_addr, 4)
    y_addr = align(b_addr + len(Bbytes), 32) + 0x0FD0 + 16 + a.yoff
    if op == "sum":
        y_addr = align(y_addr, 4)
    if op == "sm1":
        y_addr = align(y_addr, 8)
    ysz = 4 * R if op == "sum" else 8 * R if op == "sm1" else (R - 1) * ys + D
    assert y_addr + ysz + 64 <= a.memwords * 4, "increase --memwords"

    mem = bytearray(nrng.integers(0, 256, size=a.memwords * 4, dtype=np.uint8).tobytes())
    mem[a_addr:a_addr + len(A)] = (A & 0xFF).astype(np.uint8).tobytes()
    mem[b_addr:b_addr + len(Bbytes)] = Bbytes
    exp = bytearray(mem)
    if op == "sm1":
        out = np.empty(2 * R, dtype=np.int64)
        for r in range(R):
            row = A[r * D:(r + 1) * D]
            out[2 * r] = sum(int(T[rowmax[r] - x]) for x in row)
            out[2 * r + 1] = rowmax[r]
        exp[y_addr:y_addr + 8 * R] = (out & 0xFFFFFFFF).astype("<u4").tobytes()
    elif op == "sm2":
        Y = np.empty(R * D, dtype=np.int64)
        for r in range(R):
            for c in range(D):
                e = int(E[rowmax[r] - A[r * D + c]])
                v = mbqm(e, int(scale[r]), -int(expo[r])) - 128
                Y[r * D + c] = min(max(v, -128), 127)
        exp[y_addr:y_addr + R * D] = (Y & 0xFF).astype(np.uint8).tobytes()
    elif op == "sum":
        sums = A.reshape(R, D).sum(axis=1)
        exp[y_addr:y_addr + 4 * R] = (sums & 0xFFFFFFFF).astype("<u4").tobytes()
    else:
        for r in range(R):
            row = [elem(at(A, ma, r, c, a.trn), at(B, mb, r, c)) & 0xFF for c in range(D)]
            exp[y_addr + r * ys:y_addr + r * ys + D] = bytes(row)

    os.makedirs(a.out, exist_ok=True)

    def dump(path, buf):
        words = np.frombuffer(bytes(buf), dtype="<u4")
        with open(path, "w") as f:
            f.write("\n".join("%08x" % w for w in words) + "\n")

    dump(os.path.join(a.out, "mem.hex"), mem)
    dump(os.path.join(a.out, "expect.hex"), exp)
    ctrl = OPS[op] | (ma << 4) | (mb << 8) | (8 if a.trn else 0)
    vals = [a_addr, b_addr, y_addr, R, D, ctrl, o1, o2, ls, m1, sh1, m2, sh2,
            mo, sho, oo, amin, amax, a.ystride]
    with open(os.path.join(a.out, "ew_params.txt"), "w") as f:
        f.write(" ".join("%08x" % (v & 0xFFFFFFFF) for v in vals) + "\n")
    print("ew %s%s R=%d D=%d ys=%d a=%s b=%s align(a,b,y)=%d,%d,%d"
          % (op, " trn" if a.trn else "", R, D, ys, a.ma, "full" if op in ("sum", "sm1", "sm2") else a.mb,
             a_addr % 4, b_addr % 4, y_addr % 4))


if __name__ == "__main__":
    main()
