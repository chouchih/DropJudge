#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
sha256sum --quiet -c SHA256SUMS
if [[ "${1:-}" != "--verify-result" ]]; then
  echo 'Offline CPU tests with mocked transport. No Qwen requests.'
  python3 -B -m unittest -v test_recovery.py
fi
exec python3 -I -B -u recover.py "$@"
