#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One verification, all steps in order. The Gitea job and the Slurm job both call this.
#
#   verify.sh RUGNUX SETS DATA OUT
#
#   RUGNUX  a release tag (its Linux archive is downloaded), or the path of a rugnux binary
#   SETS    open, inhouse or heldout
#   DATA    the directory the inputs of that set list are relative to
#   OUT     the run directory; the same command again continues an interrupted run
#
# Needs python3 with the packages of requirements.txt ($PYTHON names another python, that of a venv
# for one), and curl. $CACHE: directory for files of the RCSB (default: pdb_cache beside OUT).
# $JOBS: sets at once in step 2 (default 8). $RELEASES: where the release archives are.
set -euo pipefail
rugnux=$1 sets=$2 data=$3 out=$4
here=$(dirname "$(readlink -f "$0")")
py=${PYTHON:-python3}
releases=${RELEASES:-https://gitea.psi.ch/mx/Jungfraujoch/releases/download}
mkdir -p "$out"
if [ ! -x "$rugnux" ]; then
    [ -x "$out/rugnux/bin/rugnux" ] || { mkdir -p "$out/rugnux"
        curl -sfL "$releases/$rugnux/rugnux-$rugnux-linux-x86_64-cuda12.tgz" | tar -xz -C "$out/rugnux"; }
    rugnux=$out/rugnux/bin/rugnux
fi
"$py" "$here/run.py" "$here/sets/$sets.json" --rugnux "$rugnux" --data "$data" --out "$out"
OMP_NUM_THREADS=1 "$py" "$here/rfree.py" "$out" --cache "${CACHE:-$out/../pdb_cache}" --jobs "${JOBS:-8}"
OMP_NUM_THREADS=1 "$py" "$here/anom.py" "$out" --cache "${CACHE:-$out/../pdb_cache}" --jobs "${JOBS:-8}"
"$py" "$here/r1.py" "$out" --cache "${CACHE:-$out/../pdb_cache}"
"$py" "$here/evaluate.py" "$out"
"$py" "$here/summarize.py" "$out" | tee "$out/summary.md"
