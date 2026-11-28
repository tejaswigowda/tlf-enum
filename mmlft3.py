"""MMLFT recognizer, paper rules (leaves copy sister weights, Lemma-2 resynthesis),
plus optional extensions. solve() returns a LIST of weight vectors realising F (beam)."""
import itertools
from fractions import Fraction
from mmlft import INF, supp, valid, is_leaf, Fail, table_to_cubes

def mml_all(F):
    sizes = sorted({len(c) for c in F}); vs = sorted(supp(F))
    key = lambda v: tuple(sum(1 for c in F if len(c) == k and v in c) for k in sizes)
    best = max(key(v) for v in vs)
    return [v for v in vs if key(v) == best]

def leaf_weights(vs, C):
    vs = set(vs); C = [(a, b) for a, b in C if a in vs and b in vs]
    w = {v: 1 for v in vs}
    for _ in range(len(vs) + 1):
        ch = False
        for a, b in C:
            if w[b] <= w[a]: w[b] = w[a] + 1; ch = True
        if not ch: return w
    raise Fail

def norm(W):
    from math import gcd
    g = 0
    for v in W.values(): g = gcd(g, int(v))
    return tuple(sorted((k, int(v) // g) for k, v in W.items()))

def chow(F, vs):
    """Chow parameters (count of true points with v=1 minus with v=0) over vars vs."""
    vs = sorted(vs); c = {v: 0 for v in vs}
    for bits in itertools.product([0, 1], repeat=len(vs)):
        on = frozenset(v for v, b in zip(vs, bits) if b)
        if any(cu <= on for cu in F):
            for v, b in zip(vs, bits): c[v] += 1 if b else -1
    return c

class NonThreshold(Exception):
    pass

class Opt:
    def __init__(self, generous=False, beam=1, ties=False, chow=False, segment=False, scale=False, exact=False):
        self.generous, self.beam, self.ties, self.chow, self.segment, self.scale = generous, beam, ties, chow, segment, scale
        self.exact = exact; self.stats = None

def combine(F, x, A, B, W, C):
    U = supp(A) | supp(B)
    W = {v: W.get(v, 1) for v in U}
    okA, mzA, moA = valid(A, W); okB, mzB, moB = valid(B, W)
    if not (okA and okB): return None
    TA = mzA + 1 if mzA > -INF else 0
    TB = moB if moB < INF else sum(W.values()) + 1
    if TB <= TA: return None
    Wf = dict(W); Wf[x] = TB - TA
    ok, mz, mo = valid(F, Wf)
    assert ok, "Lemma 1 violated?!"
    if not all(Wf[a] < Wf[b] for a, b in C if a in Wf and b in Wf): return None
    return Wf

def same_dir(Wa, Wb, vs):
    """identical up to a positive scale on vs"""
    vs = list(vs)
    if not vs: return True
    a0, b0 = Wa[vs[0]], Wb[vs[0]]
    return all(Wa[v] * b0 == Wb[v] * a0 for v in vs)

def solve(F, o, C=()):
    C = list(C)
    if is_leaf(F):
        W = leaf_weights(supp(F), C)
        if not valid(F, W)[0]: raise Fail
        return [W]
    out = {}
    for x in (mml_all(F) if o.ties else mml_all(F)[:1]):
        A = frozenset(c - {x} for c in F if x in c); B = frozenset(c for c in F if x not in c)
        sA, sB = supp(A), supp(B)
        if not (sA <= sB or sB <= sA): continue
        U = sA | sB
        big, small = (A, B) if len(sA) >= len(sB) else (B, A)
        sS = supp(small); D = U - sS
        Cbig = C + [(d, s) for d in D for s in sS]
        cands = []
        try:
            if is_leaf(big) and is_leaf(small):
                cands = [leaf_weights(U, Cbig)]
                if o.scale and D:
                    cands += [{**{v: k for v in sS}, **{d: 1 for d in D}} for k in range(2, len(U) + 2)]
            elif is_leaf(big):                       # leaf copies sister; don't-cares get smaller weight
                for Ws in solve(small, o, C):
                    m = min(Ws.values()) if Ws else 1
                    # paper rule 1: copy the sister's weights exactly; don't-cares just below (Lemma 2)
                    if not D or m > 1:
                        cands.append({**{v: Ws[v] for v in sS}, **{d: max(1, m - 1) for d in D}})
                    W = {v: 2 * Ws[v] for v in sS}; W.update({d: 1 for d in D})
                    cands.append(W)
                    if o.scale:
                        cands += [{**{v: k * Ws[v] for v in sS}, **{d: 1 for d in D}} for k in range(3, len(U) + 2)]
            elif is_leaf(small):
                cands = solve(big, o, Cbig)
            else:
                Lb = solve(big, o, Cbig); Ls = solve(small, o, C)
                for Wb in Lb:
                    for Ws in Ls:
                        if same_dir(Ws, Wb, sS):
                            cands.append(Wb)
                        elif o.generous:
                            cands.append(Wb)
                            cands.append({v: Ws.get(v, Wb[v]) for v in U})
                            if o.segment:   # points on the segment between the two vectors (rescaled)
                                sb, ss = sum(Wb[v] for v in sS), sum(Ws[v] for v in sS)
                                for lam in (Fraction(1,3), Fraction(1,2), Fraction(2,3)):
                                    # exact Fraction (was a float, Wb[v]*ss/sb: rounding changed 89 results at n = 8)
                                    W = {v: lam * Wb[v] * ss + (1 - lam) * Ws.get(v, Fraction(Wb[v] * ss, sb)) * sb for v in U}
                                    den = 1
                                    for q in W.values(): den = den * Fraction(q).denominator
                                    cands.append({v: int(Fraction(q) * den) for v, q in W.items()})
        except Fail:
            cands = []
        if o.chow:   # global proposal from F itself: Chow parameters restricted to U
            ch = chow(F, supp(F)); base = min(ch[v] for v in U)
            cands.append({v: ch[v] for v in U})
            # rank weights from Chow ordering
            ranks = sorted({ch[v] for v in U}); cands.append({v: ranks.index(ch[v]) + 1 for v in U})
        for W in cands:
            if any(w <= 0 for w in W.values()): continue
            Wf = combine(F, x, A, B, W, C)
            if Wf is not None:
                out.setdefault(norm(Wf), Wf)
                if len(out) >= o.beam: break
        if len(out) >= o.beam: break
    if not out:
        if not o.exact: raise Fail
        from exact import exact as _exact
        o.stats["exact_node"] += 1
        verdict, W, T, info = _exact(F, reduce=True, want_cert=False)
        o.stats["exact_rows"] += info["rows"]
        if verdict == "no":
            raise NonThreshold
        return [W]
    return list(out.values())[:o.beam]

def recognise(t, n, o):
    try: solve(table_to_cubes(t, n), o); return True
    except Fail: return False
