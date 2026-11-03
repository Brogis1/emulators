#!/bin/bash
# Template for pasqal-dgx (Slurm): adapt the /work/isokolov paths (venv, repo copy, FRESNEL spec).
# Heavy stress tier on CPU: ChebBackend vs emu-sv / emu-mps. Light tier first (minutes):
# TIER=light sbatch test/emu_cheb/cluster/run_stress_cpu.sh
#SBATCH --job-name=cheb_stress_cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_%x_%j.log
date; hostname
module purge; module load devel/python/3.12.11
source /work/isokolov/heisenberg_cheb/.venv/bin/activate
cd /work/isokolov/emu_cheb_bench/emulators  # repo root (emu_cheb installed: pip install -e ci/emu_cheb)
export FRESNEL_SPECS=/work/isokolov/heisenberg_cheb/fresnel_specs.json OMP_NUM_THREADS=8
export EMU_CHEB_STRESS=${TIER:-heavy} EMU_CHEB_DEVICE=cpu
python -m pytest test/emu_cheb/test_stress.py -q --durations=30 ${K:+-k "$K"}  # K="quench" sbatch ... for one family
date
