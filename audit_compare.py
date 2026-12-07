"""Compare the 1% audit (unpruned GPU path, audit/a*) with the pruned production run (n10p/s*, n10q/t*).
usage: python3 audit_compare.py            (run in /scratch/tlingego/tlf-enum)
Every audit batch must have a twin (a0, a1) in the production run with identical result columns.
Search statistics (pairs, certificates, LPs) differ between the two paths by design and are not compared."""
import glob, re, sys
NAMES = ["pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
         "canon", "labelled", "all", "selfdual_all", "verify_fail", "pool"]
RES = ["hard", "canon", "labelled", "all", "selfdual_all", "verify_fail"]
IDX = [NAMES.index(x) for x in RES]

def rows(files, want=None):
    out, params = {}, set()
    for f in files:
        for line in open(f):
            if line.startswith("#params"):
                params.add(re.sub(r" shard=\d+/\d+", "", line.strip())); continue
            if line.startswith("#") or not line.strip(): continue
            v = line.rstrip("\n").split("\t")
            if len(v) != 2 + len(NAMES) + 1: continue
            key = (int(v[0]), int(v[1]))
            if want is not None and key not in want: continue
            out[key] = tuple(int(v[2 + i]) for i in IDX)
    return out, params

aud, aparams = rows(glob.glob("audit/a*/progress.tsv"))
prod, _ = rows(glob.glob("n10p/s*/progress.tsv") + glob.glob("n10q/t*/progress.tsv"), want=set(aud))

expect = 0
for lg in glob.glob("logs/audit_a*.log"):
    m = re.findall(r"shard \d+/1600: (\d+) batches", open(lg, errors="replace").read())
    if m: expect += int(m[-1])

for p in aparams:
    if "prune=1" in p or "waves=1" not in p or "abatch=1024" not in p:
        print("WARNING: audit run with unexpected settings:", p)
missing = [k for k in aud if k not in prod]
diff = [k for k in aud if k in prod and aud[k] != prod[k]]
same = len(aud) - len(missing) - len(diff)
print(f"=== 1% audit: {len(aud):,} of {expect:,} sampled batches done (unpruned GPU path, sample b % 100 == 74)")
print(f"  identical to the pruned run: {same:,}")
print(f"  DIFFERENT:                   {len(diff):,}")
print(f"  no twin in the pruned run:   {len(missing):,}")
for k in diff[:10]:
    print(f"    A[{k[0]},{k[1]}): audit {dict(zip(RES, aud[k]))}\n{'':22}prod  {dict(zip(RES, prod[k]))}")
tot = [sum(v[i] for v in aud.values()) for i in range(len(RES))]
print("  audit totals over the sample: " + ", ".join(f"{n} {t:,}" for n, t in zip(RES, tot)))
ok = not diff and not missing and expect and len(aud) == expect
print("\nAUDIT PASS: every sampled batch matches exactly" if ok else "\nAUDIT NOT COMPLETE OR NOT CLEAN (see above)")
sys.exit(0 if ok else 1)
