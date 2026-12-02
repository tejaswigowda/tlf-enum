#!/bin/bash
# writes audit_job.sh and audit_compare.py into /scratch/tlingego/tlf-enum
cd /scratch/tlingego/tlf-enum
cat > audit_job.sh <<'EOF_JOB'
#!/bin/bash
# 1% audit of the n = 10 count on the UNPRUNED GPU path (certificate waves, no --prune).
# Sample: every batch b with b % 100 == J, J fixed in advance from a public seed:
#   J = int(sha256("A000609(10)=4728660917276019846718")) % 100 = 74
# The sample is split over 4 nodes x 4 GPUs as shards (J + 100*r)/1600, r = 0..15, whose union is b % 100 == J.
# Batches use --abatch 1024, the same batch boundaries as the pruned run, so every audit batch has a
# twin (a0, a1) in n10p/ or n10q/ and audit_compare.py checks them line by line.
#
#   for n in 0 1 2 3; do sbatch --export=ALL,NODE=$n audit_job.sh; done
#   (resubmit the same way if a job runs out of time: finished batches are kept and skipped)
#SBATCH -p public -N 1 -c 48 --gres=gpu:a100:4 --mem=480G -t 6:00:00 -o logs/audit_%j.out
set -u
cd /scratch/tlingego/tlf-enum
NODE=${NODE:?set NODE=0..3}; J=${J:-74}; K=1600; MIN=${MIN:-340}
[ -x ./tlenum ] || { echo "build the GPU binary first: module load cuda; make tlenum"; exit 1; }
mkdir -p audit logs
echo "== $(date '+%F %T') node $NODE on $(hostname): $(nvidia-smi -L | wc -l) GPUs"
for g in 0 1 2 3; do
  r=$((4 * NODE + g)); s=$((J + 100 * r))
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=12 OMP_PROC_BIND=close OMP_STACKSIZE=64M \
    ./tlenum --snapshot level9.snap --index --waves --abatch 1024 --shard $s/$K \
    --stop-after $MIN --out audit/a$r >> logs/audit_a$r.log 2>&1 &
done
wait
echo "== $(date '+%F %T') node $NODE done"
for g in 0 1 2 3; do r=$((4 * NODE + g)); echo "a$r: $(grep -h "complete\|stopping" logs/audit_a$r.log | tail -1)"; done
EOF_JOB
cat > audit_compare.py <<'EOF_CMP'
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
EOF_CMP
chmod +x audit_job.sh; bash -n audit_job.sh && python3 -m py_compile audit_compare.py && echo "audit kit written"
