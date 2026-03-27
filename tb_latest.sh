#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-runs}"
shift || true

if [ -f "${ROOT_DIR}/LATEST_RUN.txt" ]; then
  LATEST_DIR="$(cat "${ROOT_DIR}/LATEST_RUN.txt")"
else
  LATEST_DIR="$(ls -dt "${ROOT_DIR}"/run_* 2>/dev/null | head -n 1 || true)"
fi

if [ -z "${LATEST_DIR}" ]; then
  echo "No runs found in ${ROOT_DIR}"
  exit 1
fi

TB_DIR="${LATEST_DIR}/tb"
if [ ! -d "${TB_DIR}" ]; then
  echo "TensorBoard directory not found: ${TB_DIR}"
  exit 1
fi

echo "Launching TensorBoard for: ${TB_DIR}"
python tb.py --logdir "${TB_DIR}" "$@"
