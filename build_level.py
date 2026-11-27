"""Build canonical threshold-function levels 1..TARGET with one integer realization each.

Levels up to 7 are built in-process; the last level is built in parallel (one process per core,
interleaved A indices) and verified against the known counts.

usage: python3 build_level.py 8 [--procs N]
output: level{n}.npz  (tabs: packed truth tables uint8[k, 2^n/8], W: int64[k, n], T: int64[k])
"""
import sys, os, time, argparse, pickle
import numpy as np
from multiprocessing import Pool
import tlenum as T

KNOWN = {  # n: (canonical, labelled positive A000617, all threshold A000609)
    1: (3, 3, 4), 2: (5, 6, 14), 3: (10, 20, 104), 4: (27, 150, 1882), 5: (119, 3287, 94572),
    6: (1113, 244158, 15028134), 7: (29375, 66291591, 8378070864),
    8: (2730166, 68863243522, 17561539552946),
}

_L = None
def _part(args):
    k, step = args
    t0 = time.time()
    NL, st = T.extend(_L, lo=k, step=step, store=True)
    return NL["tabs"], NL["W"], NL["T"], dict(st), time.time() - t0

def save(L, path):
    np.savez_compressed(path, tabs=np.packbits(L["tabs"], axis=1, bitorder="little"), W=L["W"], T=L["T"], m=L["m"])

def load(path):
    d = np.load(path)
    m = int(d["m"]); N = 1 << m
    tabs = np.unpackbits(d["tabs"], axis=1, bitorder="little")[:, :N].astype(bool)
    return dict(m=m, tabs=tabs, W=d["W"], T=d["T"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=int)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    global _L
    L = T.level0()
    for m in range(1, a.target + 1):
        path = f"level{m}.npz"
        if os.path.exists(path):
            L = load(path); print(f"n={m}: loaded {len(L['tabs'])} functions", flush=True); continue
        t0 = time.time()
        if m < a.target or m <= 6:
            L, st = T.extend(L)
        else:
            _L = L
            with Pool(a.procs) as pool:
                parts = pool.map(_part, [(k, a.procs) for k in range(a.procs)])
            st = {}
            for p in parts:
                for key, v in p[3].items(): st[key] = st.get(key, 0) + v
            L = dict(m=m, tabs=np.concatenate([p[0] for p in parts]), W=np.concatenate([p[1] for p in parts]),
                     T=np.concatenate([p[2] for p in parts]))
        c = T.count_batch(L["tabs"], m)
        ok = KNOWN.get(m) == c if m in KNOWN else None
        print(f"n={m}: canonical {c[0]:,}  labelled positive {c[1]:,}  A000609 {c[2]:,}  "
              f"{'MATCH' if ok else ('MISMATCH' if ok is False else 'new')}  {time.time()-t0:.0f}s  stages {st}", flush=True)
        if ok is False:
            sys.exit("count mismatch: stop")
        save(L, path)

if __name__ == "__main__":
    main()
