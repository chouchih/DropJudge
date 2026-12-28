"""CPU-only regression checks for GPU settling and zero-request recovery."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import execute
import recovery_gate as gate
from transport import GPU_IDLE_ERROR, GPUNotIdle, gpu_check, readl, writej


def sample(free=32230, util=0):
    return f'0, GPU-test, Test GPU, 32760, {free}, {util}\n'


class IdleTests(unittest.TestCase):
    def test_reproduce_old_telemetry_failure_without_jobs(self):
        with patch('transport.cmdout', side_effect=[sample(util=6), '']):
            with self.assertRaisesRegex(GPUNotIdle, GPU_IDLE_ERROR) as failure:
                gpu_check(0)
        self.assertEqual(failure.exception.snapshot['util_pct'], 6)

    def test_requires_two_consecutive_passing_samples(self):
        readings = [sample(), '', sample(free=29483), '', sample(free=29484), '', sample(), '']
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'GPU_SETTLE.jsonl'
            with patch('transport.cmdout', side_effect=readings) as smi, patch('recovery_gate.time.sleep'):
                self.assertEqual(gate.wait_for_idle_gpu(log)['free_MiB'], 32230)
            self.assertEqual(smi.call_count, 8)
            self.assertEqual([x['idle_streak'] for x in readl(log)], [1, 0, 1, 2])

    def test_other_job_stops_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'GPU_SETTLE.jsonl'
            with patch('transport.cmdout', side_effect=[sample(), 'GPU-test, 123, 1000\n']), \
                 patch('recovery_gate.time.sleep') as sleep:
                with self.assertRaisesRegex(ValueError, 'other compute jobs'):
                    gate.wait_for_idle_gpu(log)
            sleep.assert_not_called()
            self.assertIn('other compute jobs', readl(log)[0]['error'])

    def test_timeout_never_returns_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'GPU_SETTLE.jsonl'
            with patch('transport.cmdout', side_effect=[sample(util=95), '']), \
                 patch('recovery_gate.time.monotonic', side_effect=[0, 0, 61]):
                with self.assertRaisesRegex(ValueError, 'did not settle'):
                    gate.wait_for_idle_gpu(log)
            self.assertEqual(readl(log)[0]['idle_streak'], 0)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.once = self.root / 'main_once'
        writej(self.root / 'STATUS.json', dict(status='BLOCKED', mode='run',
               package=gate.BASE_MANIFEST, error=GPU_IDLE_ERROR, attempts_rows=0,
               results_rows=0, retries=0, GT_reads=0))
        writej(self.root / 'CONTRACT.json', dict(phase='RRG-13E-LT', cap=2138,
               logical=2979, K=993, revision=gate.REV, model=gate.MODEL, inputs=gate.BIND,
               smoke_included=True, retries=0, package=gate.BASE_MANIFEST))
        (self.root / 'TRITON.log').write_text(
            "{'cuda_utils_loaded': True, 'kernel_copy_16_pass': True, 'vlm_requests': 0}\n")

    def test_valid_evidence_and_claim_are_append_only(self):
        self.assertEqual(gate.review_prior(self.root, self.once)['prior_status']['attempts_rows'], 0)
        original = (self.root / 'STATUS.json').read_bytes()
        target = self.root / 'recovery'
        gate.claim_recovery(self.root, target)
        with self.assertRaisesRegex(ValueError, 'recovery claim'):
            gate.review_prior(self.root, self.once)
        with self.assertRaises(FileExistsError):
            gate.claim_recovery(self.root, target)
        self.assertEqual((self.root / 'STATUS.json').read_bytes(), original)

    def test_refuses_any_prior_attempt_ledger(self):
        (self.root / 'ATTEMPTS.jsonl').touch()
        with self.assertRaisesRegex(ValueError, 'request or response evidence'):
            gate.review_prior(self.root, self.once)

    def test_refuses_prior_service_launch(self):
        (self.root / 'LAUNCH.json').touch()
        with self.assertRaisesRegex(ValueError, 'prior launch'):
            gate.review_prior(self.root, self.once)

    def test_main_once_and_old_authorization_are_refused(self):
        with patch.object(execute, 'ONCE', self.once):
            with self.assertRaises(ValueError):
                execute.auth(SimpleNamespace(mode='run', approval='RRG13E_LT_QWEN_2138_ONCE_ZERO_RETRY'))
            self.once.touch()
            with self.assertRaises(ValueError):
                execute.auth(SimpleNamespace(mode='run', approval=gate.TOKEN))


if __name__ == '__main__':
    unittest.main(verbosity=2)
