#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TP="${TP:-1}"
export PREPARE="${PREPARE:-0}"
export DERISKED="${DERISKED:-1}"
export ATTIC="${ATTIC:-0}"
exec "$SCRIPT_DIR/start.sh" "$@"
