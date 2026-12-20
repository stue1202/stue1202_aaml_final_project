#!/usr/bin/env python3
"""Generate a cp_unit (strided word copy) test case for tb_npu.

for p < planes, r < rows: copy `words` words
    src + p*splane + r*sstride -> dst + p*dplane + r*dstride

Modes:
  --transpose S H D   : BERT (0,2,1,3) transpose of [S,H,D] int8 -> [H,S,D]
  --flat N            : contiguous copy of N words (split in rows of <= 1024)
  --raw words rows planes sstride dstride splane dplane (bytes)

Outputs (in --out): mem.hex, expect.hex, cp_params.txt
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--transpose", type=int, nargs=3)
    ap.add_argument("--flat", type=int)
    ap.add_argument("--raw", type=int, nargs=7)
    ap.add_argument("--src", type=int, default=0x1000)
    ap.add_argument("--dst", type=int, default=0x100000)
    ap.add_argument("--memwords", type=int, default=1 << 21)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.transpose:
        S, H, D = a.transpose
        assert D % 4 == 0
        words, rows, planes = D // 4, S, H
        sstride, dstride, splane, dplane = H * D, D, D, S * D
    elif a.flat:
        n = a.flat
        words = min(n, 1024)
        assert n % words == 0
        rows, planes = n // words, 1
        sstride = dstride = words * 4
        splane = dplane = 0
    else:
        words, rows, planes, sstride, dstride, splane, dplane = a.raw

    src, dst = a.src, a.dst
    assert src % 4 == 0 and dst % 4 == 0

    rng = np.random.default_rng(a.seed)
    mem = bytearray(rng.integers(0, 256, size=a.memwords * 4, dtype=np.uint8).tobytes())
    exp = bytearray(mem)
    for p in range(planes):
        for r in range(rows):
            s = src + p * splane + r * sstride
            d = dst + p * dplane + r * dstride
            assert d + words * 4 <= len(mem)
            exp[d:d + words * 4] = mem[s:s + words * 4]
    # source and destination must not overlap (the copy reads mem, not exp)
    os.makedirs(a.out, exist_ok=True)

    def dump(path, buf):
        w = np.frombuffer(bytes(buf), dtype="<u4")
        with open(path, "w") as f:
            f.write("\n".join("%08x" % x for x in w) + "\n")

    dump(os.path.join(a.out, "mem.hex"), mem)
    dump(os.path.join(a.out, "expect.hex"), exp)
    vals = [src, dst, words, rows, planes, sstride, dstride, splane, dplane]
    with open(os.path.join(a.out, "cp_params.txt"), "w") as f:
        f.write(" ".join("%08x" % (v & 0xFFFFFFFF) for v in vals) + "\n")
    print("cp words=%d rows=%d planes=%d src=%x dst=%x" % (words, rows, planes, src, dst))


if __name__ == "__main__":
    main()
