"""Bitmask version of the exact layer + lean pipeline, for n up to ~10.

Points are ints over n bits (bit i = variable i). A function is given by its set of
minimal true points (= prime implicants of a positive function).

fast(F_masks, n)  -> ('yes', W, T) or ('no', (lam, mu)), every answer verified.
"""
from fractions import Fraction
from math import gcd
import numpy as np
from scipy.optimize import linprog

def table_from_min(minT, n):
    N = 1 << n
    tab = bytearray(N)
    for p in range(N):
        for c in minT:
            if c & ~p == 0:
                tab[p] = 1; break
    return tab

def min_true(tab, n):
    return [p for p in range(1 << n) if tab[p] and all(not tab[p & ~(1 << i)] for i in range(n) if p >> i & 1)]

def max_false(tab, n):
    return [q for q in range(1 << n) if not tab[q] and all(tab[q | (1 << i)] for i in range(n) if not q >> i & 1)]

def support(minT):
    s = 0
    for c in minT: s |= c
    return s

def order(tab, n, minT):
    """ge[i][j]: x_i >= x_j  (F[x_i=1,x_j=0] contains F[x_i=0,x_j=1]). Checked on minimal true points suffices
    only for the 'swap' direction, so we check on all true points with x_j=1, x_i=0."""
    N = 1 << n
    trues = [p for p in range(N) if tab[p]]
    ge = [[True] * n for _ in range(n)]
    for i in range(n):
        bi = 1 << i
        for j in range(n):
            if i == j: continue
            bj = 1 << j
            for p in trues:
                if p & bj and not p & bi and not tab[(p & ~bj) | bi]:
                    ge[i][j] = False; break
    return ge

def two_point_cert(tab, n, ge):
    """If x_i, x_j incomparable: true p (x_j=1,x_i=0) with swap false, true q (x_i=1,x_j=0) with swap false.
    Then p+q = swap(p)+swap(q) coordinate-wise: 2-asummability."""
    for i in range(n):
        for j in range(i + 1, n):
            if not ge[i][j] and not ge[j][i]:
                bi, bj = 1 << i, 1 << j
                p = next(p for p in range(1 << n) if tab[p] and p & bj and not p & bi and not tab[(p & ~bj) | bi])
                q = next(q for q in range(1 << n) if tab[q] and q & bi and not q & bj and not tab[(q & ~bi) | bj])
                return ({p: 1, q: 1}, {(p & ~bj) | bi: 1, (q & ~bi) | bj: 1})
    return None

def check_cert(cert, tab, n):
    lam, mu = cert
    if sum(lam.values()) != sum(mu.values()) or not mu: return False
    if not all(tab[p] for p in lam) or any(tab[q] for q in mu): return False
    for i in range(n):
        if sum(c for p, c in lam.items() if p >> i & 1) > sum(c for q, c in mu.items() if q >> i & 1): return False
    return True

def verify(tab, n, W, T):
    N = 1 << n
    s = np.zeros(N, dtype=np.int64)
    idx = np.arange(N)
    for i in range(n): s += ((idx >> i) & 1) * int(W[i])
    return bool(np.all((s >= T) == np.frombuffer(bytes(tab), dtype=np.uint8).astype(bool)))

def _ints(x, bound=10**7):
    fr = [Fraction(float(v)).limit_denominator(bound) for v in x]
    den = 1
    for f in fr: den = den * f.denominator // gcd(den, f.denominator)
    return [int(f * den) for f in fr]

def strength_of(ge, n):
    return [sum(ge[i][j] for j in range(n)) for i in range(n)]

def shift_leq(p, q, rank_desc):
    """p <=_shift q (rank_desc: strengths per var)."""
    a = sorted((rank_desc[i] for i in range(len(rank_desc)) if p >> i & 1), reverse=True)
    b = sorted((rank_desc[i] for i in range(len(rank_desc)) if q >> i & 1), reverse=True)
    return len(a) <= len(b) and all(x <= y for x, y in zip(a, b))

def reduce_pts(pts, below):
    keep = []
    for k, p in enumerate(pts):
        if not any(q != p and below(q, p) and (not below(p, q) or j < k) for j, q in enumerate(pts)):
            keep.append(p)
    return keep

def lp_yes(tab, n, tp, fp, ge=None):
    rows, rhs, eq = [], [], []
    for p in tp: rows.append([-(p >> i & 1) for i in range(n)] + [1]); rhs.append(0)
    for q in fp: rows.append([(q >> i & 1) for i in range(n)] + [-1]); rhs.append(-1)
    if ge is not None:
        for i in range(n):
            for j in range(n):
                if i != j and ge[i][j] and not ge[j][i]:
                    r = [0] * (n + 1); r[i] = -1; r[j] = 1; rows.append(r); rhs.append(0)
                elif i < j and ge[i][j] and ge[j][i]:
                    r = [0] * (n + 1); r[i] = 1; r[j] = -1; eq.append(r)
    res = linprog([1] * n + [0], A_ub=rows, b_ub=rhs, A_eq=eq or None, b_eq=[0] * len(eq) or None,
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if res.status == 2: return None, len(rows) + len(eq)
    assert res.status == 0, res.message
    x = _ints(res.x)
    return (x[:n], x[n]), len(rows) + len(eq)

def lp_cert(tab, n, minT, maxF):
    k, m = len(minT), len(maxF)
    A_ub = [[(p >> i & 1) for p in minT] + [-(q >> i & 1) for q in maxF] for i in range(n)]
    A_eq = [[1] * k + [0] * m, [0] * k + [1] * m]
    res = linprog([0] * (k + m), A_ub=A_ub, b_ub=[0] * n, A_eq=A_eq, b_eq=[1, 1],
                  bounds=[(0, None)] * (k + m), method="highs")
    assert res.status == 0
    x = _ints(res.x)
    return ({minT[a]: x[a] for a in range(k) if x[a]}, {maxF[b]: x[k + b] for b in range(m) if x[k + b]})

def chow_weights(tab, n):
    N = 1 << n
    arr = np.frombuffer(bytes(tab), dtype=np.uint8).astype(bool)
    idx = np.arange(N)
    ch = [int(np.sum(np.where((idx[arr] >> i) & 1, 1, -1))) for i in range(n)]
    base = min(ch)
    ranks = sorted(set(ch))
    return [[c - base + 1 for c in ch], [ranks.index(c) + 1 for c in ch]]

def try_weights(tab, n, W):
    N = 1 << n
    idx = np.arange(N)
    s = np.zeros(N, dtype=np.int64)
    for i in range(n): s += ((idx >> i) & 1) * W[i]
    arr = np.frombuffer(bytes(tab), dtype=np.uint8).astype(bool)
    if not arr.any(): return None
    mo = s[arr].min(); mz = s[~arr].max() if (~arr).any() else -1
    return (W, int(mo)) if mz < mo else None

def lp_only(tab, n):
    """Independent baseline: unreduced LP on all minimal true / maximal false points."""
    minT, maxF = min_true(tab, n), max_false(tab, n)
    r, _ = lp_yes(tab, n, minT, maxF)
    if r is None:
        cert = lp_cert(tab, n, minT, maxF); assert check_cert(cert, tab, n); return "no", cert
    assert verify(tab, n, *r); return "yes", r

def fast(tab, n, st, tree=None):
    """Lean exact pipeline. tree: optional callable(tab, n) -> weights or None (MMLFT stage)."""
    if not any(tab) or all(tab):
        st["trivial"] += 1; return "yes", None
    minT = min_true(tab, n)
    ge = order(tab, n, minT)
    cert = two_point_cert(tab, n, ge)
    if cert:
        assert check_cert(cert, tab, n); st["no_order"] += 1; return "no", cert
    for W in chow_weights(tab, n):
        r = try_weights(tab, n, W)
        if r: st["yes_chow"] += 1; return "yes", r
    if tree is not None:
        r = tree(tab, n)
        if r is not None and verify(tab, n, *r): st["yes_tree"] += 1; return "yes", r
    maxF = max_false(tab, n)
    strength = strength_of(ge, n)
    tp = reduce_pts(minT, lambda a, b: shift_leq(a, b, strength))
    fp = reduce_pts(maxF, lambda a, b: shift_leq(b, a, strength))
    r, rows = lp_yes(tab, n, tp, fp, ge)
    st["lp_rows"] += rows
    if r is not None:
        assert verify(tab, n, *r); st["yes_lp"] += 1; return "yes", r
    cert = lp_cert(tab, n, minT, maxF)
    assert check_cert(cert, tab, n); st["no_lp"] += 1; return "no", cert
