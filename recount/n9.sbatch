#!/bin/bash
#SBATCH -J rc-n9
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH --array=0-3
#SBATCH -o logs/n9_%A_%a.out
# Full n = 9 recount 4 shards.  Must give ALL MATCH again.
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
./recount run --lm lv/level8.tlv --lm1 lv/level7.tlv --lm2 lv/level6.tlv --out out/n9 --shard $SLURM_ARRAY_TASK_ID --shards 4
