"""Combine the progress files of tlenum shards (--shard i/k) into final totals, with exact integers.
usage: python3 merge_shards.py run10_s0 run10_s1 run10_s2 run10_s3
Checks that the k shards are all present with identical settings, then prints the totals and, when they apply,
the A000609 and self-dual checks.
"""
import sys, re
NAMES = ["pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
         "canon", "labelled", "all", "selfdual_all", "verify_fail", "pool"]
A609 = [2, 4, 14, 104, 1882, 94572, 15028134, 8378070864, 17561539552946, 144130531453121108]

tot = [0] * len(NAMES); seen = {}; base = None; nb = 0; secs = 0.0; nv = None
for d in sys.argv[1:]:
    for line in open(f"{d}/progress.tsv"):
        if line.startswith("#params"):
            m = re.search(r" shard=(\d+)/(\d+)", line)
            i, k = (int(m.group(1)), int(m.group(2))) if m else (0, 1)
            rest = re.sub(r" shard=\d+/\d+", "", line).strip()
            if base is None: base = (rest, k)
            elif base != (rest, k): sys.exit(f"{d} was run with different settings:\n  {rest}\nvs\n  {base[0]}")
            if i in seen: sys.exit(f"shard {i} appears twice ({seen[i]} and {d})")
            seen[i] = d
            continue
        if line.startswith("#") or not line.strip(): continue
        v = line.rstrip("\n").split("\t")
        for c in range(len(NAMES)): tot[c] += int(v[2 + c])
        secs += float(v[-1]); nb += 1
k = base[1] if base else 1
missing = [i for i in range(k) if i not in seen]
print(f"{nb} batches from {len(seen)} of {k} shards ({secs / 3600:.1f} h of batch time)")
if missing: print(f"  MISSING shards: {missing}  (totals below are partial)")
for c, n in enumerate(NAMES): print(f"  {n:13s} {tot[c]:,}")
m = re.search(r"level m=(\d+)|levels? (\d+)", base[0]) if base else None
print(f"\n  self-dual total {tot[12 + 1]:,}: it must equal A000609(n-1) for the level being built")
for n in range(1, len(A609)):
    if tot[13] == A609[n]: print(f"  self-dual check: equals A000609({n}) = {A609[n]:,}  MATCH")
for n in range(len(A609)):
    if tot[12] == A609[n]: print(f"  all-functions total equals A000609({n})  MATCH")
if tot[9]: print(f"  NOTE: {tot[9]:,} hard pairs must be resolved before the counts are final")
if tot[14]: print(f"  NOTE: {tot[14]:,} verification failures: this indicates a bug")
