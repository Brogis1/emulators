#!/bin/bash
# Template for pasqal-dgx (Slurm): adapt the /work/isokolov paths (venv, repo copy, FRESNEL spec).
#SBATCH --job-name=fid_check
#SBATCH --partition=internal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_%x_%j.log
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
module purge; module load devel/python/3.12.11
source /work/isokolov/heisenberg_cheb/.venv/bin/activate
cd /work/isokolov/emu_cheb_bench/emulators  # repo root (emu_cheb installed: pip install -e ci/emu_cheb)
export FRESNEL_SPECS=/work/isokolov/heisenberg_cheb/fresnel_specs.json OMP_NUM_THREADS=4
mkdir -p results
python test/emu_cheb/cluster/gpu_fid_check.py --sizes 10 12 14 16
date
