"""Final totals for a tlenum run: sum progress.tsv, resolve hard pairs exactly (SciPy/HiGHS), check OEIS.
usage: python3 finalize.py --level level8.tlv --out run9
"""
import argparse, math, numpy as np
from scipy.optimize import linprog
A609 = [2, 4, 14, 104, 1882, 94572, 15028134, 8378070864, 17561539552946, 144130531453121108]
NAMES = ["pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
         "canon", "labelled", "all", "selfdual_all", "verify_fail"]

def load_tlv(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"TLV1"
        m, Wl = (int(x) for x in np.fromfile(f, "<i4", 2)); k = int(np.fromfile(f, "<i8", 1)[0])
        tabs = np.fromfile(f, "<u8", k * Wl).reshape(k, Wl)
    bits = np.unpackbits(tabs.view(np.uint8), axis=1, bitorder="little")[:, :1 << m].astype(bool)
    return m, bits

def threshold_exact(F, nv):
    """True/False by LP feasibility with a margin, decided with an exact integer check of the answer."""
    N = 1 << nv; idx = np.arange(N); P = ((idx[:, None] >> np.arange(nv)) & 1).astype(float)
    tp = [p for p in range(N) if F[p] and all(not F[p & ~(1 << i)] for i in range(nv) if p >> i & 1)]
    fp = [q for q in range(N) if not F[q] and all(F[q | (1 << i)] for i in range(nv) if not q >> i & 1)]
    if not tp or not fp: return True
    A = np.vstack([np.hstack([-P[tp], np.ones((len(tp), 1))]), np.hstack([P[fp], -np.ones((len(fp), 1))])])
    b = np.concatenate([np.zeros(len(tp)), -np.ones(len(fp))])
    r = linprog(np.r_[np.ones(nv), 0], A_ub=A, b_ub=b, bounds=[(0, None)] * nv + [(None, None)], method="highs")
    if r.status == 2: return False
    for sc in (1, 2, 4, 8, 16, 1000, 10**6):
        w = np.round(r.x[:nv] * sc).astype(np.int64); s = P.astype(np.int64) @ w
        T = s[F].min()
        if (s[~F] < T).all(): return True
    raise RuntimeError("could not decide a hard pair exactly")

def count_F(F, nv):
    N = 1 << nv; idx = np.arange(N)
    rel = sum(bool((F[idx & ~(1 << i)] != F[idx | (1 << i)]).any()) for i in range(nv))
    orbit = math.factorial(nv); run = 1
    for i in range(nv - 1):
        sw = idx ^ ((((idx >> i) ^ (idx >> (i + 1))) & 1) * ((1 << i) | (1 << (i + 1))))
        if (F == F[sw]).all(): run += 1; orbit //= run
        else: run = 1
    sd = bool((F[(N - 1) ^ idx] != F).all())
    return orbit, orbit << rel, (orbit << rel) if sd else 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--level", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tot = dict.fromkeys(NAMES, 0); lines = 0
    for line in open(f"{a.out}/progress.tsv"):
        if line.startswith("#") or not line.strip(): continue
        v = line.split("\t"); lines += 1
        for i, n in enumerate(NAMES): tot[n] += int(v[2 + i])
    hard = [tuple(map(int, l.split())) for l in open(f"{a.out}/hard_pairs.tsv") if l.strip()] if __import__("os").path.exists(f"{a.out}/hard_pairs.tsv") else []
    m, bits = load_tlv(a.level) if hard else (None, None)
    added = 0
    for (ia, ib) in hard:
        F = np.concatenate([bits[ib], bits[ia]]); nv = m + 1
        if threshold_exact(F, nv):
            lab, al, sd = count_F(F, nv); tot["canon"] += 1; tot["labelled"] += lab; tot["all"] += al; tot["selfdual_all"] += sd; added += 1
    print(f"batches summed: {lines}; hard pairs resolved: {len(hard)} ({added} threshold)")
    for n in ("pairs", "canon", "labelled", "all", "selfdual_all", "verify_fail"): print(f"  {n:13s} {tot[n]:,}")
    with open(a.level, "rb") as f: f.read(4); m_level = int(np.fromfile(f, "<i4", 1)[0])
    n_new = m_level + 1
    if n_new < len(A609): print(f"  A000609({n_new}) {'MATCH' if tot['all'] == A609[n_new] else 'MISMATCH'} (expected {A609[n_new]:,})")
    else: print(f"  A000609({n_new}) = {tot['all']:,}  (new)")
    print(f"  self-dual vs A000609({n_new-1}): {'MATCH' if tot['selfdual_all'] == A609[n_new-1] else 'MISMATCH'}")

if __name__ == "__main__":
    main()
