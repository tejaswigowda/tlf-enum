"""Final merge and checks for the n = 10 pruning campaign (main shards + tail sub-shards).
usage: python3 n10final.py            (run in /scratch/tlingego/tlf-enum)
  main shards:  n10p/s<i>  (--shard i/64),   logs/s<i>.log give their batch counts
  tail shards:  n10q/t<j>  (--shard j/256),  parent shard = j % 64
A batch computed twice (by a main shard and a tail shard) must give identical counts; that is checked.
Exit code 0 only if every main shard's batches are all present and every check passes."""
import sys, glob, re, os, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--main", default="n10p"); ap.add_argument("--tail", default="n10q")
ap.add_argument("--logs", default="logs"); ap.add_argument("--K", type=int, default=64); ap.add_argument("--quiet", action="store_true")
o = ap.parse_args(); K = o.K
NAMES = ["pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
         "canon", "labelled", "all", "selfdual_all", "verify_fail", "pool"]
A609_9 = 144130531453121108
EST = {"canon": (1.4339e12, 0.0531), "all": (4.7248e21, 0.0536)}
RES = [NAMES.index(x) for x in ("hard", "canon", "labelled", "all", "selfdual_all", "verify_fail")]   # search statistics may differ between runs; results may not
rows = {}            # parent -> {(a0,a1): counts tuple}
problems = []; base = None; secs = 0.0; dup = 0
def load(f, parent):
    global base, secs, dup
    for ln, line in enumerate(open(f), 1):
        if line.startswith("#params"):
            rest = re.sub(r" shard=\d+/\d+", "", line).strip()
            if base is None: base = rest
            elif rest != base: problems.append(f"{f}: different settings")
            continue
        if line.startswith("#") or not line.strip(): continue
        v = line.rstrip("\n").split("\t")
        if len(v) != 2 + len(NAMES) + 1: problems.append(f"{f}:{ln}: malformed line"); continue
        key = (int(v[0]), int(v[1])); c = tuple(int(x) for x in v[2:2 + len(NAMES)])
        d = rows.setdefault(parent, {})
        if key in d:
            dup += 1
            if [d[key][i] for i in RES] != [c[i] for i in RES]: problems.append(f"{f}:{ln}: batch A[{key[0]},{key[1]}) computed twice with DIFFERENT results")
            continue
        d[key] = c; secs += float(v[-1])
def shard_of(f):
    for line in open(f):
        m = re.match(r"#params .* shard=(\d+)/(\d+)", line)
        if m: return int(m.group(1)), int(m.group(2))
    return None
for f in glob.glob(f"{o.main}/s*/progress.tsv") + glob.glob(f"{o.tail}/t*/progress.tsv"):
    sk = shard_of(f)
    if sk is None: continue
    load(f, sk[0] % K)
expect = {}
for lg in glob.glob(f"{o.logs}/s*.log"):
    for m in re.finditer(r"shard (\d+)/(\d+): (\d+) batches", open(lg, errors="replace").read()):
        if int(m.group(2)) == K: expect[int(m.group(1))] = int(m.group(3))
tot = dict.fromkeys(NAMES, 0); nb = 0
for p, d in rows.items():
    for c in d.values():
        for i, name in enumerate(NAMES): tot[name] += c[i]
    nb += len(d)
have = {p: len(d) for p, d in rows.items()}
incomplete = [i for i in range(K) if have.get(i, 0) != expect.get(i, -1)]
print(f"=== n = 10 campaign: {nb:,} distinct batches over {len(have)} of {K} shards ({dup:,} computed twice, compared), {secs/3600:,.1f} process-hours")
if incomplete:
    left = sorted(((expect.get(i, 0) - have.get(i, 0)), i) for i in incomplete)[::-1]
    print(f"  INCOMPLETE shards ({len(incomplete)}), most left first: " + ", ".join(f"s{i} {n} left" for n, i in left[:12]))
if not o.quiet:
    for name in NAMES: print(f"  {name:13s} {tot[name]:>34,}")
ok = not incomplete and not problems
print("\n=== checks")
def chk(cond, text):
    global ok; ok &= bool(cond); print(f"  [{'PASS' if cond else 'FAIL'}] {text}")
chk(tot["hard"] == 0, f"no unresolved (hard) pairs: {tot['hard']:,}")
chk(tot["verify_fail"] == 0, f"no failed verifications: {tot['verify_fail']:,}")
chk(not problems, f"progress files clean, duplicates identical ({len(problems)} problems)")
for p in problems[:10]: print("      " + p)
if not incomplete:
    chk(tot["selfdual_all"] == A609_9, f"self-dual total {tot['selfdual_all']:,} == A000609(9) = {A609_9:,}")
    for k, (mu, rel) in EST.items():
        chk(abs(tot[k] - mu) <= 2 * rel * mu, f"{k} {tot[k]:.4e} within 2x the 95% sample interval of {mu:.4e}")
else:
    print(f"  (self-dual so far: {100*tot['selfdual_all']/A609_9:.2f}% of A000609(9))")
print("\n" + ("A000609(10) = " + f"{tot['all']:,}" if ok else "NOT FINAL: see FAIL/INCOMPLETE above"))
sys.exit(0 if ok else 1)
