# HazyDet development study

The 12-feature M1 gate was retained for transfer. M3 adds eight local features and was explored during development. A historical output in the RRG-03 training script calls M3 a candidate. The later within-image and fold sensitivity checks determined the choice used in the paper. The five frozen M1 models used for transfer are in [source_models.json](../../experiments/RRG11_EVD4UAV/E4/frozen/source_models.json).

## Verify the published summaries

Run `python -B paper/development/check_summary.py` from the repository root. This step requires no private input. It independently sums the five held-out folds for each of six scores, checks the omit-one-fold counts and reweights the within-image concordances by the number of images. The reported M1 values are 92 positive withdrawals, 157 lost negative clearances and 84.40% mean within-image concordance. M3 gives 117, 190 and 84.80%. The fourth fold accounts for the net count differences. The aggregate check cannot verify individual detections or recreate the training split.

## Inspect or repeat fitting

The four files under [training](training/) are the unmodified RRG-03 historical fitting, testing and verification sources and dependency pins. Use a separate virtual environment with the versions in training/requirements.txt for this stage. Do not mix them with the VLM serving environment.

```sh
python -m pip install -r paper/development/training/requirements.txt
python -B paper/development/training/test_rrg03.py
```

The nine small tests cover threshold ties, referral budgets, metrics, score comparisons and model dimensions. They do not train the full gate. To repeat fitting, an authorized custodian must supply the two exact original ZIP inputs. Raw images or the aggregate tables in this repository cannot replace them.

| Flag | Required records | Expected SHA-256 |
|---|---|---|
| --rrg01 | Original features, region metadata, evaluation table and frozen folds | `9d2dc9b57d9d05bc7b7c7deb877b1ae31276fdf368a0c121f905c26ac791dc1d` |
| --phase3 | Earlier fold assignments, point actions and fold models | `9265a7a1f420137a095e3f65312f1fce10c63a28176d766fba60c524669225bb` |

With those prerequisites available, use real input paths and a new output path outside this repository. Generated files contain individual records. Keep them outside version control.

```sh
python -B paper/development/training/run_rrg03.py --rrg01 ../RRG01.zip --phase3 ../Phase3.zip --out ../local-fit
python -B paper/development/training/verify_rrg03.py --rrg01 ../RRG01.zip --phase3 ../Phase3.zip --results ../local-fit
```

These scripts train the gate on fixed features. They do not train the YOLO detector or generate the original feature archive. The [historical source directory](training/) comes from the 25 December 2026 manuscript handoff, 05_Methods/historical_code. The summary tables are TSV conversions of the recorded RRG-03 and RRG-04 fold summaries. The public checks read aggregates only.
