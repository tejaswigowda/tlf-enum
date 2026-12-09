#!/bin/bash
#SBATCH -J rc-inputs
#SBATCH -p public
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem=400G
#SBATCH -t 0-03:00
#SBATCH -o logs/inputs_%j.out
# Re-checks every stored level from scratch (realization, order, duplicates, totals vs OEIS).
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
for m in 0 1 2 3 4 5 6 7 8 9; do
  echo "=== level $m"; ./recount verify --lm lv/level$m.tlv
done
