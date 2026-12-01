"""Progress of a sharded run: batches done, throughput, projected remaining time, running totals.
usage: python3 status_n10.py run10_s0 run10_s1 run10_s2 run10_s3
"""
import sys, re, os
NAMES = ["pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
         "canon", "labelled", "all", "selfdual_all", "verify_fail", "pool"]
done = 0; total = 0; secs = 0.0; tot = [0] * len(NAMES); per = []
for d in [a for a in sys.argv[1:] if os.path.isdir(a)]:
    p = f"{d}/progress.tsv"
    if not os.path.exists(p): print(f"  {d}: not started"); continue
    k = a0 = a1 = ab = None; sh = 1; n = 0; s = 0.0
    for line in open(p):
        if line.startswith("#params"):
            k = int(re.search(r" k=(\d+)", line).group(1)); a0, a1 = map(int, re.search(r" range=(\d+),(\d+)", line).group(1, 2))
            ab = int(re.search(r" abatch=(\d+)", line).group(1)); sh = int(re.search(r" shard=\d+/(\d+)", line).group(1)); continue
        if line.startswith("#") or not line.strip(): continue
        v = line.rstrip("\n").split("\t"); n += 1; s += float(v[-1])
        for c in range(len(NAMES)): tot[c] += int(v[2 + c])
    if k is None: continue
    nb = -(-(a1 - a0) // ab); mine = nb // sh + (1 if int(re.search(r"_s(\d+)$", d.rstrip("/")).group(1) if re.search(r"_s(\d+)$", d.rstrip("/")) else 0) < nb % sh else 0)
    per.append((d, n, mine, s)); done += n; total += mine; secs = max(secs, s)
print(f"batches done: {done:,} of {total:,} ({100 * done / max(total, 1):.2f}%)")
for d, n, mine, s in per:
    rate = n / s if s else 0
    eta = (mine - n) / rate / 3600 if rate else float("nan")
    print(f"  {d:14s} {n:>9,} / {mine:,}   {s / 3600:7.1f} h of batch time   ~{eta:,.0f} h left at this rate")
print(f"running totals: canonical {tot[10]:,}   all {tot[12]:,}   self-dual {tot[13]:,}   LPs {tot[7] + tot[8]:,}")
if tot[9] or tot[14]: print(f"  ATTENTION: hard {tot[9]:,}  verify_fail {tot[14]:,}")
