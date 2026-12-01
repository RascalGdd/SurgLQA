#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" SURG_SPLITS=in,out
launcher=(python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}")
"${launcher[@]}" src/ground.py
"${launcher[@]}" src/answer.py full
python src/evaluate.py
