#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
set -eu
cd "$SLURM_SUBMIT_DIR"
hpc-inspect
hpc-preflight --device cpu
