"""Estimate n = 9 stage rates from a random sample of A's in level 8 (CPU, all cores).

For each sampled A, every candidate B is processed through the full pipeline (bit filter,
weight reuse, midpoints, Chow, certificate cache, exact LP), exactly as in the enumeration.
Combined with the exact per-A pair counts from pairs.cu, this projects the full n = 9 run.

usage: python3 sample9.py --samples 2000 [--counts counts_8.bin] [--procs N]
output: results/sample9.json
"""
import os, sys, time, json, argparse
import numpy as np
from multiprocessing import Pool
import tlenum as T
from build_level import load

_L = None
def work(alist):
    t0 = time.time()
    _, st = T.extend(_L, store=False, alist=list(alist))
    st = dict(st); st["seconds"] = time.time() - t0
    return st

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--level", type=int, default=8)
    ap.add_argument("--counts", default=None)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    global _L
    _L = load(f"level{a.level}.npz")
    if a.counts is None: a.counts = f"counts_{a.level}.bin"
    k = len(_L["tabs"])
    rng = np.random.default_rng(a.seed)
    sample = rng.choice(k, size=min(a.samples, k), replace=False)
    chunks = [sample[i::a.procs] for i in range(a.procs)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        parts = pool.map(work, chunks)
    wall = time.time() - t0
    tot = {}
    for p in parts:
        for key, v in p.items(): tot[key] = tot.get(key, 0) + v
    pairs = tot.get("pairs", 0)
    out = {"samples": int(len(sample)), "wall_seconds": wall, "cpu_seconds": tot["seconds"], "stats": tot}
    shares = {s: tot.get(s, 0) / pairs for s in ("stage2", "stage3", "stage3b", "stage4", "cert_hit", "stage5", "lp")} if pairs else {}
    out["shares"] = shares
    if os.path.exists(a.counts):
        counts = np.fromfile(a.counts, dtype="<u8")
        exact_total = int(counts.sum())
        sample_pairs_exact = int(counts[sample].sum())
        out[f"exact_total_pairs_n{a.level+1}"] = exact_total
        out["sample_pairs_check"] = {"pipeline": pairs, "gpu": sample_pairs_exact}
        scale = exact_total / max(pairs, 1)
        out[f"projection_n{a.level+1}"] = {
            "lp_calls": tot.get("lp", 0) * scale,
            "canonical_count_estimate": (tot.get("canon", 0)) * scale,
            "python_cpu_hours_at_sample_rate": tot["seconds"] * scale / 3600,
        }
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/sample_level{a.level}.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))

if __name__ == "__main__":
    main()
