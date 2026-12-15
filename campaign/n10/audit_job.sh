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
