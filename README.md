# DropJudge

**Risk-guided visual review for vehicle occupancy screening in aerial images**

[中文复现指南](README_CN.md) · [Paper results](paper/README.md) · [Experiment source](docs/REPRODUCING.md) · [v1.0.0 code archive](https://doi.org/10.5281/zenodo.25710705)

A detector can clear more candidate drop zones than a reviewer can check. DropJudge compares three rules for assigning the same number of checks. It records both the false clearances removed and the clearances lost in regions labeled negative. The experiments evaluated marked regions offline. They did not authorize or execute deliveries.

## Start here

Download the repository with **Code → Download ZIP** and extract it, or clone it. Open a terminal in the folder containing this README and the `paper` directory. With **Python 3.12** run the following command. No GPU, dataset, model weights or package installation is needed for this check.

```sh
python -B paper/replay.py
```

The run verifies the input hashes, checks the HazyDet development summaries, replays grouped comparisons and builds the six manuscript tables in temporary storage. A successful run includes these lines.

```text
Verified 6 development summaries, 5 folds and 3,221 within-image pairs from 108 images.
Verified 24 frozen contrasts, 396 leave-one-group-out rows and 4 reviewer agreement measures.
Verified 3 Lithuania contrasts and 21 leave-one-group-out rows.
Rebuilt all six tables.
```

### Save tables and figures

Use a **new output folder outside the checkout**. The commands below are alternatives. Run them from the repository root.

| Goal | Command | Additional inputs |
|---|---|---|
| Save all six editable LaTeX tables | `python -B paper/replay.py --out ../dj-tables` | None |
| Save the tables and Figures 3–7 | `python -B paper/replay.py --figures --out ../dj-charts` | Plotting packages and fonts |
| Save the tables and all seven figures | `python -B paper/replay.py --stvd-val "D:/STVD/val" --out ../dj-full` | Plotting packages, fonts and the original STVD v1 validation files |

For either figure command, first run `python -m pip install -r paper/requirements.txt`. The tested plotting setup uses Windows with Arial, Times New Roman, Calibri and Georgia. For Figures 1–2, replace the example path with your [STVD v1](https://doi.org/10.5281/zenodo.11468690) validation directory containing `images` and `labels`. [Image credits, file hashes and table order](paper/README.md#run-offline) are provided. Figure 1 illustrates earlier decisions. Figure 2A uses STVD imagery and Figure 2B reports UAVDT counts.

### Check the main results

The table counts **positive regions that still passed**. Lower counts mean fewer false clearances under the stated reference. The last column reports Risk minus Score for negative clearances, where higher values preserve more availability. Only Original, Score and Risk use the visual review budget K.

| Sample | K | Positive regions | D1 | Original | Score | Risk | Change in negative passes vs Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| UAVDT | 2,299 | 3,273 | 122 | 87 | 85 | 55 | −7 |
| EVD4UAV | 890 | 960 | 16 | 12 | 6 | 9 | +13 |
| Lithuania | 993 | 1,291 | 1 | 0 | 1 | 0 | +31 |

UAVDT informed the ranking choice. EVD4UAV and Lithuania used candidate references. The Lithuanian comparison contains a single positive pass under D1. Risk ranking therefore cannot be assumed to outperform confidence ranking in a new location. See the [full counts, denominators and intervals](paper/README.md#data-and-verification-scope).

## What can I reproduce?

| Task | Where to start | Scope |
|---|---|---|
| Verify reported comparisons | [Aggregate replay](paper/replay.py) · [Grouped data](paper/data/) | Runs offline from released summaries and archived draws. |
| Check or refit the M1 gate | [HazyDet development](paper/development/README.md) | Nine unit tests are available. Refitting requires the exact RRG-01 and Phase 3 inputs. |
| Repeat detection and visual review | [Phase commands](docs/REPRODUCING.md) · [Environments](docs/ENVIRONMENTS.md) | Requires the original D1 checkpoint, model files, images and frozen inputs. |
| Verify blind-review agreement | [Contingency counts](paper/data/RRG12AB/04_Data/audit_contingencies.tsv) | Anonymous counts support agreement calculations. Private reviewer forms and links are excluded. |

The [Zenodo v1.0.0 DOI](https://doi.org/10.5281/zenodo.25710705) identifies the original source-only snapshot. The `paper/` directory was added later. For the paper replay, record the exact Git commit or later release containing that directory. Read the [archive limits](docs/ARCHIVE_SCOPE.md) before attempting full inference.

**Troubleshooting.** If `paper/replay.py` is missing, check your working directory and release version. If a digest check fails, restore the original files. If an output directory exists, choose a new path. For a font error, run the table-only command first and check the Windows font installation. Do not disable the validation checks.

---

## Original experiment archive

DropJudge is a research code archive for selective vehicle-occupancy review of
query regions in aerial imagery. The experiments distinguish letting a region
pass, withholding a pass, and referring it for confirmation. They compare
how fixed review budgets are allocated, rather than treating every image as a
model request. This archive is not a deployment or real-world safety claim.

[Chinese overview](README_CN.md) | [Experiment index and commands](docs/REPRODUCING.md) |
[Archive coverage and omissions](docs/ARCHIVE_SCOPE.md)

## Method

1. **D1** evaluates a frozen detector on each full image and query-centered crop.
   Region scoring uses the maximum confidence of boxes that intersect the
   query circle. It also retains nearby-box and crop-padding features. Invalid
   or unsupported detections are handled by each phase's archived fail-closed
   rules.
2. **M1** combines five full-image quality measures with seven detector
   features. Each frozen fold scales the input and produces a probability
   using its archived logistic model. With the recorded fold thresholds, at
   least three votes withdraw an eligible D1 pass to `CONFIRM`. Other D1 actions
   do not become passes.
3. **Original** uses the frozen original router; intersecting that list with
   M1 passes determines the actual budget `K`, with no refill. **Score** takes
   the highest full-precision D1 scores among eligible passes. **Risk**
   (`M1_RISK_SV`) ranks the same pool by the mean of the five
   probability-to-threshold ratios. The comparator arms take the same
   `K`; ties follow each archived choice of query-ID order.
4. **S-V review** places the fixed query outline on a full and local view, uses
   the frozen question and strict response schema, and deduplicates shared
   review positions. For selected passing positions, a valid `yes` withdraws
   the pass and `no` preserves it. `unsure` and invalid content map to
   `CONFIRM` where a phase's contract permits the run to continue. An actual
   request failure is not filled in as a negative.

## Layout

- [experiments/](experiments/) holds phase-specific snapshots with their original
  relative module paths. This is intentional: historical programs rely on
  sibling modules or bind them by digest.
- [src/](src/) indexes the canonical detection, risk, routing, VLM and evaluation
  modules in those snapshots; it is not a second implementation.
- [configs/](configs/) indexes the frozen protocol, parameter and model identity
  files. [analysis/](analysis/) and [figures/](figures/) point to the preserved
  statistical and plotting entry points.
- [tests/](tests/) has the source archive integrity check and a synthetic-only
  CPU test allowlist. [docs/SOURCE_MANIFEST.tsv](docs/SOURCE_MANIFEST.tsv)
  records origin, byte size and SHA-256 of the archived source files.

## Data and environment

The experiments use UAVDT, [EVD4UAV](https://github.com/HMS97/EVD4UAV), and
[Drone Imagery Object Detection - YOLO, Mendeley Data V1](https://doi.org/10.17632/2x835nv2nh.1)
for the Lithuania panel. Use the original distributions and each phase's
recorded file identities and geometry. Acquire access independently from
the publishers or the data custodian. Dataset releases, masks, labels,
query rosters, private reference files and any sealed test sets are not
distributed by this repository.

See [environment profiles](docs/ENVIRONMENTS.md) for the historical Python,
Pillow, NumPy, Torch and serving versions. D1 requires the original local
`best.pt` checkpoint; the public YOLO package is not a substitute for its
weights. Qwen uses [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. The archived identity
records contain the already recorded D1 checksum and Qwen file checksums.
Stage dependencies and weights in an authorized environment, not in Git.
The small M1 parameter files contain fold weights, scaling parameters,
thresholds, feature names and aggregate counts, not training rows.

## Reproduction and evaluation

Start with the [ordered phase index](docs/REPRODUCING.md). The sequence is
input identity and blind projection, fixed D1 outputs, CPU feature and M1
replay, task-lock construction, authorized S-V execution, prediction lock,
then separately authorized reference evaluation. A source snapshot alone is
not the full experiment: omitted, separately held inputs must be restored
exactly where the phase expects them. Do not regenerate a missing frozen
input, disable its guard, or use an old authorization to start a new run.

For archive checks and the offline synthetic subset:

```sh
python3 -B tests/verify_archive.py
bash tests/run_offline_cpu.sh
```

Evaluation keeps positive, negative and unresolved references distinct;
only `PASS` is counted as a release. The scripts report paired changes
in the applicable denominators, use group-resampled bootstrap intervals,
leave-one-group-out checks and fixed-action sensitivity analysis where
specified. Coverage, center-versus-overlap mismatch, sparse positive
events, uncertain site independence and historical exposure limit the
interpretation. The supplements do not prove stable superiority across
datasets. See [statistical entry points](analysis/README.md) and the
[archive limits](docs/ARCHIVE_SCOPE.md).

No general redistribution license is assigned by this code archive.
Underlying datasets, models and any third-party tools retain their own
terms. Credential-free code here does not convey data or inference approval.
