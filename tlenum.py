"""Enumerate canonical (ordered) positive threshold functions by pair recursion.

Level m holds every positive threshold function on m variables that is regular in the
order x0 >= x1 >= ... >= x_{m-1} (exactly one per permutation class), each with a
realisation (W, T).

Level m+1: F = x_m * A + B with x_m the weakest variable, A = F|x_m=1, B = F|x_m=0.
F is ordered-threshold  <=>  A, B ordered-threshold on m vars,
                             B <= A,  A|x_i=0 <= B|x_i=1 for all i   (order conditions)
                             and A, B share a weight vector          (Lemma 1, any split var)
Stages per candidate pair: (1) bit filters, (2) W_A realises B, (3) W_B realises A,
(4) Chow weights of F, (5) exact LP.  Every accepted F is verified on all points.
"""
import sys, time, pickle, math, collections
import numpy as np
from exact2 import lp_yes, lp_cert, check_cert, min_true, max_false, verify
from scipy.optimize import linprog
from fractions import Fraction

def robust_int(tab, n, mT, mF):
    """Re-solve with a margin of 1 on every constraint and try several roundings; return verified (W, T) or None."""
    rows = [[-(p >> i & 1) for i in range(n)] + [1] for p in mT] + [[(q >> i & 1) for i in range(n)] + [-1] for q in mF]
    rhs = [-1] * len(mT) + [-1] * len(mF)
    for scale in (1, 4, 16):
        res = linprog([1] * n + [0], A_ub=rows, b_ub=[scale * v for v in rhs], bounds=[(0, None)] * n + [(None, None)], method="highs")
        if res.status != 0: return None
        x = res.x
        cands = [[int(round(v)) for v in x]]
        for bound in (10**3, 10**5, 10**7):
            fr = [Fraction(float(v)).limit_denominator(bound) for v in x]
            den = 1
            for f in fr: den = den * f.denominator // np.gcd(den, f.denominator)
            cands.append([int(f * den) for f in fr])
        for c in cands:
            if all(w >= 0 for w in c[:n]) and verify(tab, n, c[:n], c[n]): return c[:n], c[n]
    return None

BIG = 1 << 60

def points(m):
    idx = np.arange(1 << m)
    return ((idx[:, None] >> np.arange(m)[None, :]) & 1).astype(np.int64)   # (N, m)

def level0():
    return dict(m=0, tabs=np.array([[False], [True]]), W=np.zeros((2, 0), dtype=np.int64), T=np.array([1, 0]))

def pack(tabs):
    """bool (k, N) -> list of python ints"""
    k, N = tabs.shape
    by = np.packbits(tabs, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in by]

def thresholds(S, tabs):
    """For each row: (maxzero, minone) of sums S over false/true points."""
    mo = np.where(tabs, S, BIG).min(1)
    mz = np.where(~tabs, S, -BIG).max(1)
    return mz, mo

CACHE = 4000

def extend(L, lo=0, hi=None, log=None, store=True, step=1, certs=True, alist=None, progress=None, errlog=None):
    m = L["m"]; N = 1 << m
    tabs, W, T = L["tabs"], L["W"], L["T"]
    k = len(tabs); hi = k if hi is None else hi
    P = points(m)                       # (N, m)
    PT = P.T
    def Srows(idx):                     # sums under each function's own weights, only for the rows asked
        return W[idx] @ PT
    mzS = np.empty(k, dtype=np.int64); moS = np.empty(k, dtype=np.int64)
    for c0 in range(0, k, 65536):       # chunked: bounded memory even for millions of functions
        Sc = W[c0:c0 + 65536] @ PT
        mzS[c0:c0 + 65536], moS[c0:c0 + 65536] = thresholds(Sc, tabs[c0:c0 + 65536])
    del Sc
    ints = pack(tabs)
    # order-condition masks
    Mi0 = [sum(1 << p for p in range(N) if not p >> i & 1) for i in range(m)]
    full = (1 << N) - 1
    # packed words for vectorised subset tests
    nw = max(1, N // 64)
    words = np.zeros((k, nw), dtype=np.uint64)
    for r, v in enumerate(ints):
        for w in range(nw):
            words[r, w] = (v >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
    def to_words(v):
        return np.array([(v >> (64 * w)) & 0xFFFFFFFFFFFFFFFF for w in range(nw)], dtype=np.uint64)
    P2 = points(m + 1)                  # (2N, m+1)
    out_tabs, out_W, out_T = [], [], []
    cache_T = [np.zeros((0, 2 * N), dtype=bool), np.zeros((0, 2 * N), dtype=bool)] if certs else None
    st = collections.Counter()
    t0 = time.time()
    def flush():
        if not out_tabs: return
        Ft = np.array(out_tabs, dtype=bool); Fw = np.array(out_W, dtype=np.int64); Ftt = np.array(out_T, dtype=np.int64)
        SFv = Fw @ P2.T; mzv, mov = thresholds(SFv, Ft)
        assert (((Ftt <= mov) & (Ftt > mzv)) | ~Ft.any(1)).all(), "verification failed"
        c = count_batch(Ft, m + 1)
        st["canon"] += c[0]; st["labelled"] += c[1]; st["all"] += c[2]
        out_tabs.clear(); out_W.clear(); out_T.clear()
    for a in (alist if alist is not None else range(lo, hi, step)):
      try:
            A = ints[a]
            R = 0
            for i in range(m):
                R |= ((A & Mi0[i]) << (1 << i)) & full
            notA = to_words(~A & full); Rw = to_words(R)
            ok = np.all((words & notA) == 0, axis=1) & np.all((words & Rw) == Rw, axis=1)
            cand = np.nonzero(ok)[0]
            st["pairs"] += len(cand)
            if len(cand) == 0: continue
            Bt = tabs[cand]
            # stage 2: A's weights realise B?
            sA = Srows(a)
            mzB, moB = thresholds(np.broadcast_to(sA, Bt.shape), Bt)
            ok2 = mzB < moB
            TA = mzS[a] + 1 if mzS[a] > -BIG else 0
            sumA = int(W[a].sum())
            for j in np.nonzero(ok2)[0]:
                TB = int(moB[j]) if moB[j] < BIG else sumA + 1
                out_tabs.append(np.concatenate([Bt[j], tabs[a]])); out_W.append(np.append(W[a], TB - TA)); out_T.append(TB)
            st["stage2"] += int(ok2.sum())
            rest = cand[~ok2]
            if len(rest) == 0: continue
            # stage 3: each B's weights realise A?
            a_row = tabs[a]
            mzA, moA = thresholds(Srows(rest), np.broadcast_to(a_row, (len(rest), N)))
            ok3 = mzA < moA
            for j in np.nonzero(ok3)[0]:
                b = rest[j]
                TA3 = int(mzA[j]) + 1 if mzA[j] > -BIG else 0
                TB3 = int(moS[b]) if moS[b] < BIG else int(W[b].sum()) + 1
                out_tabs.append(np.concatenate([tabs[b], a_row])); out_W.append(np.append(W[b], TB3 - TA3)); out_T.append(TB3)
            st["stage3"] += int(ok3.sum())
            rest = rest[~ok3]
            if len(rest) == 0: continue
            # stage 3b: weight vectors between W_A and W_B (convexity of the realisation cones)
            sa = int(W[a].sum()) or 1
            done3 = np.zeros(len(rest), dtype=bool)
            for la, lb in ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1)):
                sb = W[rest].sum(1, keepdims=True); sb[sb == 0] = 1
                Wm = la * W[a][None, :] * sb + lb * W[rest] * sa
                g = np.gcd.reduce(np.concatenate([Wm, np.ones((len(rest), 1), dtype=np.int64) * 0], 1), axis=1); g[g == 0] = 1
                Wm = Wm // g[:, None]
                Sm = Wm @ P.T
                mzA_, moA_ = thresholds(Sm, np.broadcast_to(a_row, (len(rest), N)))
                mzB_, moB_ = thresholds(Sm, tabs[rest])
                good = (mzA_ < moA_) & (mzB_ < moB_) & ~done3
                for j in np.nonzero(good)[0]:
                    TA_ = int(mzA_[j]) + 1 if mzA_[j] > -BIG else 0
                    TB_ = int(moB_[j]) if moB_[j] < BIG else int(Wm[j].sum()) + 1
                    out_tabs.append(np.concatenate([tabs[rest[j]], a_row])); out_W.append(np.append(Wm[j], TB_ - TA_)); out_T.append(TB_)
                done3 |= good
            st["stage3b"] += int(done3.sum())
            rest = rest[~done3]
            if len(rest) == 0: continue
            # stage 4: Chow weights of F
            F = np.concatenate([tabs[rest], np.broadcast_to(a_row, (len(rest), N))], axis=1)   # (r, 2N)
            cnt = F.astype(np.int64) @ (2 * P2 - 1)                                           # Chow params (r, m+1)
            cands_W = [cnt - cnt.min(1, keepdims=True) + 1]
            rk = np.argsort(np.argsort(cnt, axis=1, kind="stable"), axis=1) + 1                # rank-ish weights
            cands_W.append(rk)
            done = np.zeros(len(rest), dtype=bool)
            for Wc in cands_W:
                SF = Wc @ P2.T
                mz, mo = thresholds(SF, F)
                good = (mz < mo) & ~done
                for j in np.nonzero(good)[0]:
                    out_tabs.append(F[j]); out_W.append(Wc[j].astype(np.int64)); out_T.append(int(mo[j]))
                done |= good
            st["stage4"] += int(done.sum())
            # stage 4.5: cached non-threshold certificates (true points / false points index sets)
            left = np.nonzero(~done)[0]
            if len(left) and cache_T is not None and len(cache_T[0]):
                CT, CZ = cache_T[0], cache_T[1]                       # (c, 2N) bool
                Fl = F[left]
                # cert valid for f  <=>  all its true-points are true in f and all its false-points are false in f
                missT = (~Fl).astype(np.uint8) @ CT.T.astype(np.uint8)   # (r, c) count of cert-true points false in f
                hitZ = Fl.astype(np.uint8) @ CZ.T.astype(np.uint8)       # count of cert-false points true in f
                rej = ((missT == 0) & (hitZ == 0)).any(1)
                st["cert_hit"] += int(rej.sum())
                left = left[~rej]
            # stage 5: exact LP (and certificate on rejection, added to the cache)
            for j in left:
                tab = bytearray(F[j].astype(np.uint8).tobytes())
                mT, mF = min_true(tab, m + 1), max_false(tab, m + 1)
                r, _ = lp_yes(tab, m + 1, mT, mF)
                st["lp"] += 1
                if r is not None and not verify(tab, m + 1, *r):
                    r = robust_int(tab, m + 1, mT, mF)
                    if r is None:
                        st["lp_unverified"] += 1; continue
                    st["lp_rerounded"] += 1
                if r is not None:
                    Wl, Tl = r
                    out_tabs.append(F[j]); out_W.append(np.array(Wl, dtype=np.int64)); out_T.append(int(Tl))
                    st["stage5"] += 1
                elif cache_T is not None:
                    lam, mu = lp_cert(tab, m + 1, mT, mF)
                    assert check_cert((lam, mu), tab, m + 1)
                    ct = np.zeros(2 * N, dtype=bool); ct[list(lam)] = True
                    cz = np.zeros(2 * N, dtype=bool); cz[list(mu)] = True
                    cache_T[0] = np.vstack([cache_T[0], ct[None]])[-CACHE:]
                    cache_T[1] = np.vstack([cache_T[1], cz[None]])[-CACHE:]
                    st["cert_new"] += 1
            if not store and len(out_tabs) > 2000: flush()
            if log and (a // step) % 500 == 0:
                print(f"  m={m}->{m+1} A {a}/{hi} {dict(st)} {time.time()-t0:.0f}s", file=log, flush=True)
      except Exception as e:
        st['errors'] += 1
        if errlog is not None: errlog.append((int(a), repr(e)[:300]))
      finally:
        if progress is not None: progress(st)
    if not store:
        flush()
        return None, st
    NL = dict(m=m + 1, tabs=np.array(out_tabs, dtype=bool).reshape(-1, 2 * N),
              W=np.array(out_W, dtype=np.int64).reshape(-1, m + 1), T=np.array(out_T, dtype=np.int64))
    # verification of every realisation
    SF = NL["W"] @ P2.T
    mz, mo = thresholds(SF, NL["tabs"])
    Tn = NL["T"]
    okv = (Tn <= mo) & (Tn > mz) | (~NL["tabs"].any(1))
    assert okv.all(), "a realisation failed verification"
    return NL, st

def count_batch(F, n):
    r, N = F.shape; idx = np.arange(N)
    rel = np.zeros(r, dtype=np.int64)
    for i in range(n):
        b = 1 << i
        rel += (F[:, idx & ~b] != F[:, idx | b]).any(1)
    orbit = np.full(r, math.factorial(n), dtype=np.int64)
    run = np.ones(r, dtype=np.int64)
    for i in range(n - 1):
        sw = idx ^ ((((idx >> i) ^ (idx >> (i + 1))) & 1) * ((1 << i) | (1 << (i + 1))))
        sym = (F == F[:, sw]).all(1)
        run = np.where(sym, run + 1, 1)
        # divide orbit by run length incrementally: dividing by (run) each time run grows gives run!
        orbit = np.where(sym, orbit // run, orbit)
    return r, int(orbit.sum()), int((orbit * (1 << rel)).sum())

def counts(L):
    """canonical count, labelled positive count, all-threshold count (A000609)."""
    m = L["m"]; tabs = L["tabs"]; N = 1 << m
    idx = np.arange(N)
    lab = 0; allc = 0
    for t in tabs:
        rel = 0; blocks = []; cur = 1
        for i in range(m):
            b = 1 << i
            if (t[idx & ~b] != t[idx | b]).any(): rel += 1
        for i in range(m - 1):
            swapped = idx ^ ((((idx >> i) ^ (idx >> (i + 1))) & 1) * ((1 << i) | (1 << (i + 1))))
            if (t == t[swapped]).all(): cur += 1
            else: blocks.append(cur); cur = 1
        blocks.append(cur)
        orbit = math.factorial(m)
        for b in blocks: orbit //= math.factorial(b)
        lab += orbit; allc += orbit * (1 << rel)
    return len(tabs), lab, allc

if __name__ == "__main__" and sys.argv[1] == "part":
    # python3 tlenum.py part <level_file> <lo> <hi> <out>
    L = pickle.load(open(sys.argv[2], "rb"))
    lo, step = int(sys.argv[3]), int(sys.argv[4]); hi = len(L["tabs"])
    log = open(sys.argv[5] + ".log", "w")
    t0 = time.time()
    _, st = extend(L, lo, hi, log=log, store=False, step=step)
    st["seconds"] = int(time.time() - t0)
    pickle.dump(dict(st), open(sys.argv[5], "wb"))
    print(dict(st), file=log, flush=True)
    sys.exit(0)

if __name__ == "__main__":
    target = int(sys.argv[1])
    L = level0()
    for m in range(target):
        t0 = time.time()
        L, st = extend(L)
        c = counts(L)
        print(f"n={L['m']}: canonical {c[0]}, labelled positive {c[1]}, all threshold (A000609) {c[2]} "
              f"| {dict(st)} | {time.time()-t0:.1f}s", flush=True)
        pickle.dump(L, open(f"level{L['m']}.pkl", "wb"))
