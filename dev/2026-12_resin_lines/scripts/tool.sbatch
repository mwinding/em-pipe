#!/bin/bash
# One em-pipe Python script with its arguments as a Slurm job, for the tools without an sbatch of their own
# (tools/ortho_views.py, and this folder's scripts). Submitted from the em-pipe clone:
#   sbatch [--mem 64G --time 02:00:00] dev/2026-12_resin_lines/scripts/tool.sbatch tools/ortho_views.py SPEC.json OUT_DIR

#SBATCH --job-name=resin_lines
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --mail-type=FAIL

set -eo pipefail
cd "${EM_PIPE_ROOT:-$SLURM_SUBMIT_DIR}"
source slurm/env.sh

python -u "$@"
