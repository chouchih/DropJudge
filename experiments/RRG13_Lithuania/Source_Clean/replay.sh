#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
if [ "$#" != 2 ]; then echo "Usage: bash replay.sh INPUT_FOLDER NEW_OUTPUT_FOLDER"; exit 2; fi
BASE="$(cd "$(dirname "$0")" && pwd)"
python3 "$BASE/code/test_clean.py" -v
python3 "$BASE/run.py" "$1" "$2"
python3 "$BASE/code/priority.py" "$1" "$2/output" "$2/evidence"
python3 "$BASE/code/queue_cn.py" "$2/output"
python3 "$BASE/verify_bundle.py" "$2/output"
