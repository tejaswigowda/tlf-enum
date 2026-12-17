#!/bin/bash
#SBATCH -J rc-v9
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 0-01:00
#SBATCH -o logs/verify9_%j.out
# Level 9 re-check, now also printing A109455(9) from the symmetry-block formula.
export PATH=$HOME/.conda/envs/recount/bin:$PATH
cd "$SLURM_SUBMIT_DIR"; export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
./recount verify --lm lv/level9.tlv
