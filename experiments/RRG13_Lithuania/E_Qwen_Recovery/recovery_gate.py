"""Bounded read-only GPU settling and a zero-request recovery guard."""
import ast
import json
import os
from pathlib import Path
import time

from panel import BIND
from transport import CAP, GPU_IDLE_ERROR, GPUNotIdle, LOGICAL, MODEL, REV, append, gpu_check, readj, require

TOKEN = 'RRG13E_LT_GPU_SETTLE_RECOVERY_ONCE'
BLOCKED_RUN = Path('/var/tmp/DropJudge_LT13E_Qwen_Formal_64211')
RECOVERY_OUT = BLOCKED_RUN / 'DropJudge_RRG13E_LT_GPU_Settle_Recovery'
PREP = Path('/var/tmp/DropJudge_LT13E_CPU_64211')
QPY = Path('/var/tmp/DropJudge_RRG11E5_Run1/R1_compat/venv/bin/python')
BASE_MANIFEST = '383fb8af734ae5d82c41d6a3449dfe7fa123bfc378ca8e85fb27b3d470a36dd2'
CLAIM = 'GPU_SETTLE_RECOVERY_ONCE.json'


def review_prior(root, once):
    require(root.is_dir() and root.resolve() == root and root.stat().st_uid == os.geteuid(),
            'expected original blocked run directory')
    forbidden = ['ATTEMPTS.jsonl', 'RESULTS.jsonl', 'PREDICTION_LOCK.json',
                 'LAUNCH.json', 'SERVER.log', 'RELEASE.json', 'GPU_BEFORE.json', CLAIM]
    require(not os.path.lexists(once) and not any(os.path.lexists(root / n) for n in forbidden),
            'prior launch, recovery claim, request or response evidence')
    for n in ('STATUS.json', 'CONTRACT.json', 'TRITON.log'):
        p = root / n
        require(p.is_file() and not p.is_symlink(), 'missing original evidence: ' + n)
    status = readj(root / 'STATUS.json')
    require(status['status'] == 'BLOCKED' and status['mode'] == 'run' and status['package'] == BASE_MANIFEST
            and status['error'] == GPU_IDLE_ERROR
            and all(status[k] == 0 for k in ('attempts_rows', 'results_rows', 'retries', 'GT_reads')),
            'original run is not the zero-request GPU gate failure')
    triton = (root / 'TRITON.log').read_text().splitlines()
    probe = ast.literal_eval(triton[-1])
    require(probe['cuda_utils_loaded'] is True and probe['kernel_copy_16_pass'] is True
            and probe['vlm_requests'] == 0, 'original Triton probe not confirmed')
    contract = readj(root / 'CONTRACT.json')
    require(tuple(contract[k] for k in ('phase', 'cap', 'logical', 'K', 'revision', 'model', 'inputs',
                                       'smoke_included', 'retries', 'package'))
            == ('RRG-13E-LT', CAP, LOGICAL, 993, REV, MODEL, BIND, True, 0, BASE_MANIFEST),
            'original frozen contract does not match')
    return {'original_run': str(root), 'prior_status': status, 'prior_contract': contract}


def claim_recovery(root, out):
    with (root / CLAIM).open('x', encoding='utf-8') as f:
        json.dump({'out': str(out), 'cap': CAP, 'prior_requests': 0, 'automatic_retry': False}, f)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def wait_for_idle_gpu(log, timeout=60):
    # Only the original idle thresholds are polled. Other compute jobs fail immediately.
    deadline = time.monotonic() + timeout
    idle_samples = 0
    while time.monotonic() < deadline:
        try:
            snapshot = gpu_check(0)
        except GPUNotIdle as error:
            idle_samples = 0
            snapshot = error.snapshot
        except Exception as error:
            append(log, {'at_unix': time.time(), 'error': str(error), 'idle_streak': 0})
            raise
        else:
            idle_samples += 1
        append(log, {'at_unix': time.time(), 'gpu': snapshot, 'idle_streak': idle_samples})
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if idle_samples == 2:
            return snapshot
        time.sleep(min(2, remaining))
    raise ValueError('GPU did not settle within the 60 second readiness window; no service started')
