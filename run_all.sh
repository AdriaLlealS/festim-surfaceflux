#!/bin/bash
# Runs the test cases of one dimension in series (FESTIM 2.2, one process each) and writes
# the case_*.csv files in OUT (default: results/ of the repository).
# Run from the repository root, or pass --chdir=<repository root> to sbatch:
#   sbatch --partition=P --time=00:50:00 --export=ALL,FESTIM_PREFIX=/path/to/env run_all.sh 1d|2d|3d|test [OUT]
#   FESTIM_PREFIX=/path/to/env bash run_all.sh 1d|2d|3d|test [OUT]
# FESTIM_PREFIX: a conda env with FESTIM 2.2 (dolfinx 0.10, MPICH).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --job-name=festim_issue
set -euo pipefail
: "${FESTIM_PREFIX:?set FESTIM_PREFIX to a conda env with FESTIM 2.2}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
REPO=$PWD
[ -f "$REPO/case_1d.py" ] || { echo "run from the repository root (now in $PWD)" >&2; exit 2; }
OUT=$(realpath -m "${2:-$REPO/results}")
mkdir -p "$OUT"
cd "$OUT"
run() { echo "== $*"; "$FESTIM_PREFIX/bin/mpiexec" -launcher fork -n 1 "$FESTIM_PREFIX/bin/python" -s "$REPO/$@"; }

case "$1" in
1d)
    for outlet in recomb zero; do
        for cells in 25 50 100 200; do
            run case_1d.py --outlet $outlet --cells $cells
            run case_1d.py --outlet $outlet --cells $cells --sink
        done
    done ;;
2d)
    for outlet in recomb zero; do
        for n in 16 32 64; do run case_2d.py --outlet $outlet --n $n; done
    done ;;
3d)
    for outlet in recomb zero; do
        for n in 8 16 24; do run case_3d.py --outlet $outlet --n $n; done
    done ;;
test)  # quick check on coarse meshes
    for outlet in recomb zero; do
        run case_2d.py --outlet $outlet --n 8
        run case_3d.py --outlet $outlet --n 4
    done ;;
*)
    echo "usage: run_all.sh 1d|2d|3d|test [OUT]" >&2
    exit 2 ;;
esac
