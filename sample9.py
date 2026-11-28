"""Estimate next-level stage rates from a random sample of A's (CPU, all cores).

Robust version: small batches, progress with ETA, partial results saved after every batch,
per-A errors captured (never fatal), bounded memory per worker.

usage: python3 sample9.py --level 8 --samples 10000 [--batch 40] [--procs 24]
output: results/sample_level{L}.json (rewritten after every batch)
"""
import os, sys, time, json, argparse
import numpy as np
from multiprocessing import Pool
import tlenum as T
from build_level import load

_L = None
def work(batch):
    t0 = time.time(); errs = []
    _, st = T.extend(_L, store=False, alist=[int(a) for a in batch], errlog=errs)
    st = dict(st); st["seconds"] = time.time() - t0; st["A_done"] = len(batch)
    return st, errs, [int(a) for a in batch]

def summarise(tot, done_A, counts, level, wall, errs):
    pairs = tot.get("pairs", 0)
    out = {"level": level, "A_done": len(done_A), "wall_seconds": wall, "cpu_seconds": tot.get("seconds", 0),
           "stats": tot, "errors": errs[:50]}
    if pairs:
        out["shares"] = {s: tot.get(s, 0) / pairs for s in
                         ("stage2", "stage3", "stage3b", "stage4", "cert_hit", "stage5", "lp", "lp_unverified")}
    if counts is not None and pairs:
        exact_total = int(counts.sum()); sample_exact = int(counts[np.array(done_A)].sum())
        scale = exact_total / max(sample_exact, 1)
        out[f"exact_total_pairs_n{level+1}"] = exact_total
        out["sample_pairs_check"] = {"pipeline": pairs, "gpu": sample_exact}
        out[f"projection_n{level+1}"] = {
            "lp_calls": tot.get("lp", 0) * scale,
            "canonical_count_estimate": tot.get("canon", 0) * scale,
            "python_cpu_hours_at_sample_rate": tot.get("seconds", 0) * scale / 3600,
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=8)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--procs", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    global _L
    _L = load(f"level{a.level}.npz")
    k = len(_L["tabs"])
    cpath = f"counts_{a.level}.bin"
    counts = np.fromfile(cpath, dtype="<u8") if os.path.exists(cpath) else None
    rng = np.random.default_rng(a.seed)
    sample = rng.choice(k, size=min(a.samples, k), replace=False)
    batches = [sample[i:i + a.batch] for i in range(0, len(sample), a.batch)]
    os.makedirs("results", exist_ok=True)
    out_path = f"results/sample_level{a.level}.json"
    tot, done_A, errs = {}, [], []
    t0 = time.time()
    print(f"level {a.level}: {k:,} functions; sampling {len(sample):,} A's in {len(batches)} batches on {a.procs} workers", flush=True)
    with Pool(a.procs) as pool:
        for j, (st, e, batch) in enumerate(pool.imap_unordered(work, batches), 1):
            for key, v in st.items(): tot[key] = tot.get(key, 0) + v
            done_A += batch; errs += e
            wall = time.time() - t0
            json.dump(summarise(tot, done_A, counts, a.level, wall, errs), open(out_path, "w"), indent=2, default=float)
            eta = wall / j * (len(batches) - j)
            print(f"  batch {j}/{len(batches)}  A {len(done_A):,}  pairs {tot.get('pairs',0):,}  lp {tot.get('lp',0):,}  "
                  f"errors {tot.get('errors',0)}  {wall/60:.1f} min elapsed, ETA {eta/60:.1f} min", flush=True)
    print(json.dumps(summarise(tot, done_A, counts, a.level, time.time() - t0, errs), indent=2, default=float))

if __name__ == "__main__":
    main()
