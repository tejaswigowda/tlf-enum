"""Fill the n-variable column of Table 4.1 from level{n}.npz (CPU, all cores).

rows: 2007 unate cascades (exhaustive), chain-shaped trees and 2008 MMLFT rules (exhaustive or sampled),
      all four LP-free extensions (sampled by default; they cost ~40 ms per function at n = 8 in Python).

usage: python3 column8.py --level 8 [--paper-sample 0] [--ext-sample 20000] [--procs N]
       --paper-sample 0 means exhaustive for the chain and 2008 rows.
output: results/column_level{n}.json
"""
import os, time, json, argparse, math
import numpy as np
from multiprocessing import Pool
from build_level import load
from mmlft import table_to_cubes, is_leaf, supp
from mmlft3 import Opt, recognise, mml_all

def cascade(F):
    if is_leaf(F) in ("const0", "const1", "and", "or"): return True
    singles = {next(iter(c)) for c in F if len(c) == 1}
    if singles:
        G = frozenset(c for c in F if len(c) > 1)
        return (not (supp(G) & singles)) and cascade(G)
    common = frozenset.intersection(*F)
    return bool(common) and cascade(frozenset(c - common for c in F))

def merges(F):
    if is_leaf(F): return 0
    x = mml_all(F)[0]
    A = frozenset(c - {x} for c in F if x in c); B = frozenset(c for c in F if x not in c)
    return (0 if (is_leaf(A) or is_leaf(B)) else 1) + merges(A) + merges(B)

_TABS = None; _N = None
def to_int(row): return int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")

def job(args):
    kind, idx = args
    c = {"n": 0, "cascade": 0, "chain": 0, "paper": 0, "ext": 0}
    for i in idx:
        t = to_int(_TABS[i]); F = table_to_cubes(t, _N); c["n"] += 1
        if kind == "base":
            c["cascade"] += cascade(F); c["chain"] += (merges(F) == 0); c["paper"] += recognise(t, _N, Opt())
        else:
            c["ext"] += recognise(t, _N, Opt(scale=True, generous=True, ties=True, segment=True, beam=4, chow=True))
    return c

def ci(p, n):  # 95% normal interval half-width, in percentage points
    return 196 * math.sqrt(max(p * (1 - p), 1e-12) / n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=8)
    ap.add_argument("--paper-sample", type=int, default=0)
    ap.add_argument("--ext-sample", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    global _TABS, _N
    L = load(f"level{a.level}.npz"); _TABS, _N = L["tabs"], a.level
    k = len(_TABS); rng = np.random.default_rng(7)
    res = {"level": a.level, "canonical": k}
    for kind, size in (("base", a.paper_sample), ("ext", a.ext_sample)):
        idx = np.arange(k) if (size == 0 or size >= k) else rng.choice(k, size=size, replace=False)
        chunks = [idx[i::a.procs * 8] for i in range(a.procs * 8)]
        t0 = time.time(); tot = {}
        with Pool(a.procs) as pool:
            for j, c in enumerate(pool.imap_unordered(job, [(kind, ch) for ch in chunks])):
                for key, v in c.items(): tot[key] = tot.get(key, 0) + v
                if j % max(1, len(chunks) // 10) == 0:
                    print(f"  {kind}: {tot['n']:,}/{len(idx):,} functions, {time.time()-t0:.0f}s", flush=True)
        n = tot["n"]; exhaustive = n == k
        rows = ("cascade", "chain", "paper") if kind == "base" else ("ext",)
        for r in rows:
            p = tot[r] / n
            res[r] = {"count": tot[r], "of": n, "percent": 100 * p, "exhaustive": exhaustive,
                      "ci95_pp": None if exhaustive else ci(p, n)}
        res[f"{kind}_seconds"] = time.time() - t0
        print(json.dumps({r: res[r] for r in rows}, indent=1), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/column_level{a.level}.json", "w"), indent=2)

if __name__ == "__main__":
    main()
