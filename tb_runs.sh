#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-runs}"
shift || true

echo "Launching TensorBoard for: ${ROOT_DIR}"
python tb.py --logdir "${ROOT_DIR}" "$@"
