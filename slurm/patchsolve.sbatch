#!/bin/bash
# Patch solve: every tile's patches tied to the same place in the next slice (run: array over z-chunks, from the
# preview thumbnails), then one solve of every patch's gain and offset in every slice over the whole run
# (solve -> output_dir/work/patchsolve[/<output>]/maps.npz; for patchsolve.enabled)
# Usage: sbatch slurm/patchsolve.sbatch CONFIG run|solve [extra args]   (normally submitted by run_pipeline.sh)
# run: thumbnails only, ~0.2 s per tile slice. solve: one dense factor per slice is kept, about
# slices x (tiles x 64)^2 x 8 bytes (35h: ~16 GB); give the solve job its memory in the config's slurm: section.

#SBATCH --job-name=em-patchsolve
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --mail-type=FAIL

set -eo pipefail
CONFIG=$1; shift
cd "${EM_PIPE_ROOT:-$SLURM_SUBMIT_DIR}"
source slurm/env.sh

python -u -m pipeline.patchsolve --config "$CONFIG" "$@"
