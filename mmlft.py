"""MMLFT threshold recognizer after Gowda & Vrudhula (2008), for positive functions.

A function is a frozenset of cubes (frozensets of variable indices), taken to be the
complete sum (all prime implicants), which for a positive function is its set of
minimal true points.

Root is declared a single threshold gate iff bottom-up weight assignment succeeds at
every node without restructuring.

mode="paper":    children must end up with identical weights (Lemma 1). Leaves copy the
                 sister's weights (leaf rules 1-6). A variable missing from one child's
                 vector is filled in from the other and the child is re-validated
                 (a light stand-in for 'weight resynthesis'). Any disagreement on a
                 shared variable -> declared non-threshold.
mode="generous": additionally, on disagreement try A's whole vector for B and B's for A
                 (still LP-free).
"""
import itertools
from functools import lru_cache

INF = float("inf")

def supp(F):
    return frozenset().union(*F) if F else frozenset()

def evaluate_range(F, W):
    """For weight dict W (covering supp(F) and maybe more), return (maxzero, minone)."""
    vs = sorted(W)
    maxzero, minone = -INF, INF
    for bits in itertools.product([0, 1], repeat=len(vs)):
        on = frozenset(v for v, b in zip(vs, bits) if b)
        s = sum(W[v] for v in on)
        if any(c <= on for c in F):
            minone = min(minone, s)
        else:
            maxzero = max(maxzero, s)
    return maxzero, minone

def valid(F, W):
    mz, mo = evaluate_range(F, W)
    return mz < mo, mz, mo

def mml(F):
    sizes = sorted({len(c) for c in F})
    vs = sorted(supp(F))
    def key(v):
        return tuple(sum(1 for c in F if len(c) == k and v in c) for k in sizes)
    best = max(key(v) for v in vs)
    return min(v for v in vs if key(v) == best)   # arbitrary tie-break: lowest index

def is_leaf(F):
    if not F:                       return "const0"
    if F == frozenset([frozenset()]): return "const1"
    if len(F) == 1:                 return "and"
    if all(len(c) == 1 for c in F): return "or"
    return None

def default_leaf(F):
    kind = is_leaf(F)
    W = {v: 1 for v in supp(F)}
    return W

class Fail(Exception):
    pass

def fit(F, W):
    """Given weights W, return thresholds interval (lo, hi]: any T with lo < T <= hi works."""
    ok, mz, mo = valid(F, W)
    if not ok:
        raise Fail
    return mz, mo

def solve(F, mode, stats):
    """Return weight dict W over supp(F) and threshold T realising F, or raise Fail."""
    if is_leaf(F):
        W = default_leaf(F)
        mz, mo = fit(F, W)
        return W, (mz + 1 if mz > -INF else 0)
    x = mml(F)
    A = frozenset(c - {x} for c in F if x in c)
    B = frozenset(c for c in F if x not in c)
    sA, sB = supp(A), supp(B)
    # Lemma 5: supports must be nested
    if not (sA <= sB or sB <= sA):
        stats["lemma5"] += 1
        raise Fail
    U = sA | sB
    leafA, leafB = is_leaf(A), is_leaf(B)

    def extend(W, filler):
        return {v: W.get(v, filler.get(v, 1)) for v in U}

    candidates = []
    if leafA and leafB:
        WA = default_leaf(A if len(sA) >= len(sB) else B)
        candidates = [extend(WA, {})]
    elif leafA:
        WB, _ = solve(B, mode, stats)
        candidates = [extend(WB, {})]
    elif leafB:
        WA, _ = solve(A, mode, stats)
        candidates = [extend(WA, {})]
    else:
        WA, _ = solve(A, mode, stats)
        WB, _ = solve(B, mode, stats)
        common = set(WA) & set(WB)
        if all(WA[v] == WB[v] for v in common):
            candidates = [extend(WA, WB)]
        else:
            stats["weight_mismatch"] += 1
            if mode == "paper":
                raise Fail
            candidates = [extend(WA, WB), extend(WB, WA)]
    for W in candidates:
        try:
            mzA, moA = fit(A, W)
            mzB, moB = fit(B, W)
        except Fail:
            continue
        TA = mzA + 1 if mzA > -INF else 0                 # smallest valid T for A
        TB = moB if moB < INF else sum(W.values()) + 1    # largest valid T for B
        if TB > TA:
            Wf = dict(W); Wf[x] = TB - TA
            ok, mz, mo = valid(F, Wf)
            if not ok or not (mz < TB <= mo):
                stats["bug"] += 1
                raise Fail
            return Wf, TB
    stats["fit_fail"] += 1
    raise Fail

def table_to_cubes(t, n):
    ones = [i for i in range(1 << n) if t >> i & 1]
    sets = [frozenset(k for k in range(n) if i >> k & 1) for i in ones]
    return frozenset(s for s in sets if not any(o < s for o in sets))

def recognise(t, n, mode, stats):
    F = table_to_cubes(t, n)
    try:
        solve(F, mode, stats)
        return True
    except Fail:
        return False
