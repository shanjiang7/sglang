#!/usr/bin/env bash
set -e 

REPO_DIR="/scratch/10226/shawnraul/sglang"
IMAGE="/scratch/10226/shawnraul/sglang_dev.sif"

echo "[1/3] Loading modules..."
module load gcc
module load tacc-apptainer

echo "[2/3] Entering Apptainer container..."
apptainer exec --nv \
  -B "${REPO_DIR}:${REPO_DIR}" \
  "${IMAGE}" \
  bash -lc "
    unset PROMPT_COMMAND
    unset VSCODE_SHELL_INTEGRATION
    cd ${REPO_DIR}
    if [ -d .venv ]; then source .venv/bin/activate; fi
    exec bash --noprofile --norc
  "