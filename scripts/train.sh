#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
launcher=(python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}")
"${launcher[@]}" src/ftc.py
SURG_SPLITS=train "${launcher[@]}" src/ground.py
SURG_SPLITS=train "${launcher[@]}" src/answer.py fixed
python src/policy.py
"${launcher[@]}" src/train_joint.py
