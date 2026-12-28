# DropJudge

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
