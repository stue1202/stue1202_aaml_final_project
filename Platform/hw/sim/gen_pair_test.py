#!/usr/bin/env python3
"""Random feed-forward pair for tb_npu.cpp: FC1 (records its all-zero output
columns) followed by FC2 (skips them, optionally with the grouped copy of W).

  --live L      number of FC1 output columns that are non-zero in some row
  --runs        live columns are contiguous instead of random
Writes mem.hex, expect.hex and pair_params.txt (15 values per FC, see
gen_fc_test.py, then the address of the grouped weights of FC2).
"""
import argparse
import os
import random

import numpy as np

INT32_MAX = (1 << 31) - 1


def mbqm(x, mult, shift):
    """vectorised MultiplyByQuantizedMultiplier for shift <= 0, |x| < 2^31"""
    ab = x.astype(np.int64) * np.int64(mult)
    v = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    q = np.where(v >= 0, v >> 31, -((-v) >> 31))
    e = -shift
    mask = (1 << e) - 1
    rem = q & mask
    return (q >> e) + (rem > (mask >> 1) + (q < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--m", type=int, default=125)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--mid", type=int, default=2048)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--live", type=int, default=100)
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--memwords", type=int, default=1 << 21)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    r = np.random.default_rng(a.seed)
    M, K, D, N, L = a.m, a.k, a.mid, a.n, a.live
    assert N % 32 == 0 and D % 4 == 0 and L <= D

    live = np.zeros(D, bool)
    if a.runs:
        s = rng.randint(0, D - L)
        live[s:s + L] = True
    else:
        live[r.permutation(D)[:L]] = True
    X = r.integers(-128, 128, size=(M, K), dtype=np.int64)
    W1 = r.integers(-128, 128, size=(D, K), dtype=np.int64)
    W2 = r.integers(-128, 128, size=(N, D), dtype=np.int64)
    zp = rng.randint(-128, 60)                      # FC1 output zero point
    io1, oo2 = rng.randint(-127, 128), rng.randint(-128, 127)
    m1, m2 = rng.randint(1 << 30, INT32_MAX), rng.randint(1 << 30, INT32_MAX)
    s1 = -max(4, int(np.log2(74 * 74 * np.sqrt(K) / 60)))
    s2 = -max(4, int(np.log2(100 * 74 * np.sqrt(max(L, 1)) / 60)))
    B1 = r.integers(-(1 << 14), 1 << 14, size=D, dtype=np.int64)
    B1[~live] = -(1 << 28)
    B2 = r.integers(-(1 << 17), 1 << 17, size=N, dtype=np.int64)
    acc = (X + io1) @ W1.T
    Y1 = np.clip(mbqm(acc + B1, m1, s1) + zp, zp, 127)
    dead = live & (Y1 == zp).all(0)                 # random column that came out dead
    B1[dead] += 1 << 26
    Y1 = np.clip(mbqm(acc + B1, m1, s1) + zp, zp, 127)
    assert ((Y1 != zp).any(0) == live).all()
    Y2 = np.clip(mbqm((Y1 - zp) @ W2.T + B2, m2, s2) + oo2, -128, 127)
    WG = W2.reshape(N // 32, 32, D).transpose(0, 2, 1)
    BS = 2048 * 32                                  # fixed distance between blocks

    pos = [0x0F40]

    def place(size, al, off=0):
        p = (pos[0] + al - 1) // al * al + off
        pos[0] = p + size
        return p

    ax = place(M * K, 16)
    aw1, ab1 = place(D * K, 16, 0x1F0), place(4 * D, 16, 0x30)
    ay1 = place(M * D, 32, 16)
    aw2, ab2 = place(N * D, 16, 0x24), place(4 * N, 16)
    ay2 = place(M * N, 32, 0xFE0)
    awg = place(N // 32 * BS, 4096)
    assert pos[0] + 64 <= a.memwords * 4
    mem = bytearray(r.integers(0, 256, size=a.memwords * 4, dtype=np.uint8).tobytes())

    def put(buf, addr, v, t="i1"):
        b = v.astype("<" + t).tobytes()
        buf[addr:addr + len(b)] = b

    put(mem, ax, X); put(mem, aw1, W1); put(mem, ab1, B1, "i4")
    put(mem, aw2, W2); put(mem, ab2, B2, "i4")
    for b in range(N // 32):
        put(mem, awg + b * BS, WG[b])
    exp = bytearray(mem)
    put(exp, ay1, Y1); put(exp, ay2, Y2)
    os.makedirs(a.out, exist_ok=True)
    for name, buf in (("mem.hex", mem), ("expect.hex", exp)):
        with open(os.path.join(a.out, name), "w") as f:
            f.write("\n".join("%08x" % w for w in np.frombuffer(bytes(buf), dtype="<u4")) + "\n")
    p = [ax, aw1, ab1, ay1, M, K, D, io1, zp, m1, s1, zp, 127, 1, 0,
         ay1, aw2, ab2, ay2, M, D, N, -zp, oo2, m2, s2, -128, 127, 1, 0, awg]
    with open(os.path.join(a.out, "pair_params.txt"), "w") as f:
        f.write(" ".join("%08x" % (v & 0xFFFFFFFF) for v in p) + "\n")
    print("pair M=%d K=%d mid=%d N=%d live=%d runs=%d zp=%d (distinct Y2 %d)"
          % (M, K, D, N, L, a.runs, zp, len(np.unique(Y2))))


if __name__ == "__main__":
    main()
