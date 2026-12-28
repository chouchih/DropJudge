#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: bash run_cpu.sh ABS_DATA_ROOT ABS_NEW_RUN_ROOT [ABS_EXISTING_UAVDT_ZIP]\n' >&2
  exit 2
fi
data="$1"; target="$2"; hist="${3:-}"
[[ "$data" == /* && "$target" == /* && ( -z "$hist" || "$hist" == /* ) ]] || { echo 'Absolute paths required' >&2; exit 2; }
[[ -d "$data/EVD4UAV" && ! -e "$target" ]] || { echo 'Data missing or target exists' >&2; exit 2; }
mkdir -p "$(dirname "$target")"
mkdir "$target"
py="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
args=()
if [[ -n "$hist" ]]; then args=(--history-uavdt-zip "$hist"); fi
{
  date -u
  "$py" --version
  "$py" -c 'import PIL; print("Pillow",PIL.__version__)'
  "$py" code/verify_package.py
  "$py" -m unittest discover -s tests -v
  "$py" -u code/review.py --data-root "$data" --out "$target/review" "${args[@]}"
  "$py" code/intake.py --filled "$target/review/forms" --evidence-root "$target/review" --out "$target/blank_intake"
  cat "$target/blank_intake/STATUS.json"
} 2>&1 | tee "$target/ACTUAL_RUN.log"
"$py" code/package_results.py --run-dir "$target/review" --log "$target/ACTUAL_RUN.log" --intake-dir "$target/blank_intake" --out "$target/DropJudge_RRG11E1R_Review_Results.zip"
