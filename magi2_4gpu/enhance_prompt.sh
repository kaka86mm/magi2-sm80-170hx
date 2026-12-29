#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MAGI2_ROOT:-$(dirname "$SCRIPT_DIR")}"
VENV="${MAGI2_VENV:-$ROOT/venv}"

if [[ -d "$VENV/bin" ]]; then
  export PATH="$VENV/bin:$PATH"
fi
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""

if [[ -f "$SCRIPT_DIR/.pe.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.pe.env"
  set +a
fi

PYTHON="$(command -v python3 || echo "$VENV/bin/python")"
exec "$PYTHON" -m magi2_4gpu.pe_client "$@"
