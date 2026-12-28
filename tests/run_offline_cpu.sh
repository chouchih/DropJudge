#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
py="${PYTHON:-python3}"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_AUTOINSTALL=false

run() {
  local phase="$1"
  shift
  printf '\n%s\n' "$phase"
  (cd "$root/experiments/$phase" && "$py" -B "$@")
}

run RRG05_UAVDT_Transfer -m unittest -v \
  test_transfer.TransferTest.test_feature_order \
  test_transfer.TransferTest.test_raw_threshold_and_tie \
  test_transfer.TransferTest.test_disabled_threshold \
  test_transfer.TransferTest.test_keep_nonpass \
  test_transfer.TransferTest.test_logistic_scaling \
  test_transfer.TransferTest.test_constant_image_stats \
  test_transfer.TransferTest.test_image_identity_fail_closed \
  test_transfer.TransferTest.test_evaluator_synthetic_counts
run RRG09_UAVDT -m unittest discover -s tests -p test_http_transport.py -v
run RRG13_Lithuania/Source_Clean/code -m unittest -v test_clean
run RRG13_Lithuania/D_D1_Routes code/tests.py
run RRG13_Lithuania/E_Qwen_Recovery test_gpu_settle.py
run RRG13_Lithuania/F_Reference_CPU code/tests.py
