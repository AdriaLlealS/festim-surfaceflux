#!/bin/bash
# monoblock_3d.py on one node, MPI over the tasks of the job; arguments are passed through.
# The job runs in the repository root: submit from there, or pass --chdir=<repository root>.
#   sbatch --partition=P --ntasks=24 --time=02:00:00 --export=ALL,FESTIM_PREFIX=/path/to/env \
#       monoblock/run_monoblock.sh --out OUT [--stub] [--final-time 1e7]
# FESTIM_PREFIX: a conda env with FESTIM 2.2 (dolfinx 0.10, MPICH).
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --job-name=monoblock_3d
set -euo pipefail
: "${FESTIM_PREFIX:?set FESTIM_PREFIX to a conda env with FESTIM 2.2}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
[ -f monoblock/monoblock_3d.py ] || { echo "run from the repository root (now in $PWD)" >&2; exit 2; }

"$FESTIM_PREFIX/bin/mpiexec" -launcher fork -n "${SLURM_NTASKS:-1}" \
    "$FESTIM_PREFIX/bin/python" -s "$PWD/monoblock/monoblock_3d.py" "$@"
