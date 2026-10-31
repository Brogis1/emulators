#!/bin/bash
# Template for pasqal-dgx (Slurm): adapt the /work/isokolov paths (venv, repo copy, FRESNEL spec).
#SBATCH --job-name=cheb_vs_mps
#SBATCH --partition=internal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_%x_%j.log
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
module purge; module load devel/python/3.12.11
source /work/isokolov/heisenberg_cheb/.venv/bin/activate
cd /work/isokolov/emu_cheb_bench/emulators  # repo root (emu_cheb installed: pip install -e ci/emu_cheb)
export FRESNEL_SPECS=/work/isokolov/heisenberg_cheb/fresnel_specs.json OMP_NUM_THREADS=8
mkdir -p results
python examples/emu_cheb/benchmarks/cheb_vs_mps.py run results/cheb_vs_mps_gpu.json --codes gpu --sizes ${SIZES:-4 6 8 10 12 14 16} --traj 100  # SIZES="4 6 8 10" sbatch ... for a short run
date
