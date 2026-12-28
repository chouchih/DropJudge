# Phase index and reproduction commands

Run commands from the named phase directory, not from the repository root,
unless stated otherwise. The commands below use placeholders for inputs that
are not distributed. Original whole-package verification may require the
custodian's complete, version-matched package rather than this source
projection. A missing input is a blocker, not permission to recreate it.

| Phase | Base directory | Order and entry points |
| --- | --- | --- |
| RRG-05 UAVDT | `experiments/RRG05_UAVDT_Transfer` | `run_transfer.py` for CPU evaluation of the frozen folds with original images, detected features and reference protocol. |
| RRG-09 UAVDT | `experiments/RRG09_UAVDT` | `rrg09.py verify` and `prepare`; separately authorized `infer`; `evaluate` only after the full response lock, then `export`. This is the HTTP-repaired source. |
| RRG-11 E0/E1 | `experiments/RRG11_EVD4UAV/E0_E1` | Validate and replay evidence using `code/e0_replay.py`, construct the fixed candidate sample with `code/e1_sample.py`, and verify native image/annotation assets with `code/e0_native.py` on the custodian side. |
| RRG-11 E1R/E1C | `experiments/RRG11_EVD4UAV/E1R` and `E1C` | `run_cpu.sh` (review outputs only), `code/intake.py` (review form structure, not approval). The E1C evaluation and reference tools are in a separate, reference-side directory. |
| RRG-11 E2/E3 | `experiments/RRG11_EVD4UAV/E2` and `E3_D1` | CPU-only E2 `code/preflight.py` and `code/server_preflight.py`. On the host, E3 `run_d1.py` and `pack_results.py` require the externally retained authorization and isolated blind projection. |
| RRG-11 E4/E5 | `experiments/RRG11_EVD4UAV/E4`, `E5`, `E5_R2` | `run_host.py` freezes the equal-budget routes; original E5 has `host.py prepare` and a separate authorized `infer` command. The archived R2 entry point `RUN_R2.sh` is bound to the recorded zero-request failures. It is not a general-purpose retry tool. |
| RRG-12A / R5 | `experiments/RRG12A_BlindReview`, `R5_Audit` | `Teacher_Replay/05_Replay/verify.py` checks aggregated agreement and contrasts. `R5_Audit/verify.py` verifies the separate audit evidence package. Retain human forms and linkage data outside this repository. |
| RRG-12B | `experiments/RRG12B_EqualBudget` | `CPU_Preflight/preflight.py`, then the original no-retry inference package and authorized wrapper. Only post-lock, run `Final_CPU/evaluate.py` with the locked responses and private inputs. |
| RRG-13 Lithuania | `experiments/RRG13_Lithuania` | `Source_Clean`, `F_Reference_CPU/code/sample.py` for the frozen panel selection implementation, `C_Blind_CPU/verify.py`, `D_D1_Routes/code/run.py`, `E_Qwen_Recovery/execute.py`, and the separate `F_Reference_CPU` and `F_Report_Replay` analyses. |

## Representative commands after access and input checks

```sh
# RRG-09 CPU preparation and post-completion evaluation
python3 -B rrg09.py prepare --run "$NEW_RUN" --images-dir "$UAVDT_IMAGE_DIR"
# Only after a complete, separately authorized run:
python3 -B rrg09.py evaluate --run "$COMPLETED_RUN"

# RRG-12B, CPU preflight and reference-side evaluation are separate steps
python3 -B CPU_Preflight/preflight.py --uavdt "$UAVDT_ARCHIVE" --out "$NEW_CPU"
# In Final_CPU, with the retained private inputs and complete locked result:
python3 -B evaluate.py --results-zip "$LOCKED_RESULTS_ZIP" --out "$NEW_EVALUATION"

# Lithuania D, cold CPU preparation (not detector inference)
python3 -B code/run.py prepare --blind "$LT_BLIND_ROOT" --out "$NEW_CPU"
# Lithuania E, in the distinct E_Qwen_Recovery base directory
python3 -B execute.py prepare --blind "$LT_BLIND_ROOT" --out "$NEW_PREPARED"
python3 -B execute.py probe --out "$NEW_PROBE"
# Read-only replay of completed predictions, not a call to the service
python3 -B execute.py verify --out "$COMPLETED_SV_RUN"
```

Individual scripts document exact paths and phase-specific option names.
Do not use a recovery copy for a new deployment or reset an existing
one-time marker. The archive's own test runner does not invoke any of
these live or reference-side commands.
