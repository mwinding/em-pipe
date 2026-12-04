#!/bin/bash
# Layout relation: at every tile layout change, an 8 x 8 map per new tile from the slices either side, applied to the
# whole new layout -> output_dir/work/layoutrel[/<output>]/relations.npz
# Usage: sbatch slurm/layoutrel.sbatch CONFIG [extra args]   (normally submitted by run_pipeline.sh)
# Thumbnails of the slices at the changes and the overlaps' patch bins of those slices: minutes.

#SBATCH --job-name=em-layoutrel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --mail-type=FAIL

set -eo pipefail
CONFIG=$1; shift
cd "${EM_PIPE_ROOT:-$SLURM_SUBMIT_DIR}"
source slurm/env.sh

python -u -m pipeline.layoutrel --config "$CONFIG" "$@"
