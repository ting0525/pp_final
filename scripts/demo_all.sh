#!/usr/bin/env bash
# ==============================================================================
# NTHU Parallel Programming Final Project — Unified Readable Live Demo
# Usage on gpu4:
#   cd ~/sgm-pp
#   srun -p nvidia --gres=gpu:nvidia:1 --mem=16G -t 00:05:00 bash scripts/demo_all.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/demo_all.py "$@"
