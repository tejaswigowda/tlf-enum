#!/bin/bash
#SBATCH -J rc-small
#SBATCH -p public
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH -t 0-02:00
#SBATCH -o logs/small_%j.out
# Recount n = 2..8 and compare with OEIS; n = 8 a second time through the two-level down-set path used at n = 10.
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
for m in 1 2 3 4 5 6 7; do
  rm -rf out/n$((m+1)); /usr/bin/time -f "n=$((m+1)) wall %e s" ./recount run --lm lv/level$m.tlv --lm1 lv/level$((m-1)).tlv --out out/n$((m+1)) 2>/dev/null
  echo "=== n=$((m+1))"; python3 merge.py out/n$((m+1)) $((m+1))
done
rm -rf out/n8b; /usr/bin/time -f "n=8 two-level wall %e s" ./recount run --lm lv/level7.tlv --lm1 lv/level6.tlv --lm2 lv/level5.tlv --out out/n8b 2>/dev/null
echo "=== n=8 (two-level index)"; python3 merge.py out/n8b 8
