#!/bin/bash -l
# The same verification as a Slurm job on PSI's Ra cluster. NOT TESTED YET.
#
#   sbatch ra.sbatch RUGNUX SETS        e.g.  sbatch ra.sbatch 1.0.2 heldout
#
# Submit it from the directory that holds dataset-verification/ (a checkout at a tag), the data
# (open/ inhouse/ heldout/) and a python environment venv/ with gemmi and numpy. The result is in
# results/SETS-RUGNUX/. A job that reached its time limit is continued by the same command.
#SBATCH --job-name=verify
#SBATCH --partition=gpu-rhel9
#SBATCH --qos=gpu-day
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
module use MX unstable
module load ccp4/9.0
set -eu
PYTHON=venv/bin/python CACHE=pdb_cache JOBS=16 dataset-verification/verify.sh "$1" "$2" "$2" "results/$2-$1"
