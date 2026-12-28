# Reproducing the vehicle screening results

**Risk-guided visual review for vehicle occupancy screening in aerial images**

How should a fixed number of visual checks be allocated among provisional clearances? Each observation is a circular query. A positive PASS is a false clearance under the applicable reference. A negative PASS retains availability. Referrals and withdrawals both remove a PASS. No flight, delivery or final referral outcome was observed.

## Results at a glance

Each pair gives positive / negative PASS counts. The two denominators are listed separately. Unresolved regions are reported in the files and excluded from both denominators.

| Sample | Positive / negative n | K per reviewed policy | D1 | M1 | Original | Score | Risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| UAVDT | 3,273 / 14,101 | 2,299 | 122 / 10,915 | 101 / 10,847 | 87 / 10,742 | 85 / 10,689 | 55 / 10,682 |
| EVD4UAV | 960 / 6,096 | 890 | 16 / 5,595 | 15 / 5,576 | 12 / 5,548 | 6 / 5,551 | 9 / 5,564 |
| Lithuania | 1,291 / 6,729 | 993 | 1 / 5,580 | 1 / 5,540 | 0 / 5,521 | 1 / 5,498 | 0 / 5,529 |

D1 and M1 request no visual checks. K applies to Original, Score and Risk separately. A common request can be reused across policies. M1_RISK_SV is the full Risk policy. D1_SCORE_SV is the Score policy, with the same gate and reviewer.

Relative to D1, Risk removed 67 of 122 positive passes on UAVDT (54.92%) and 7 of 16 on EVD4UAV (43.75%). This includes 21 and 1 referrals respectively. It also removed 233 and 31 negative passes. For the narrower comparison of allocation rules, Risk left 30 fewer positive passes than Score on UAVDT but 3 more on EVD4UAV. The associated changes in negative passes were −7 and +13. UAVDT informed the ranking choice. EVD4UAV and Lithuania use candidate references. On Lithuania the single positive pass under D1 was withdrawn by both Original and Risk. These samples cannot establish a universally preferable ranking or a real-world collision rate.

## Run offline

From the repository root, use Python 3.12. The first command uses only the standard library. It checks the input hashes, reproduces the grouped analysis below and builds the six table fragments in temporary storage. The second also saves the tables. Use a **new output directory outside the checkout** each time.

```sh
python -B paper/replay.py
python -B paper/replay.py --out ../dropjudge-tables
```

To draw Figures 3–7 install the packages listed below. The drawing environment used Windows, Times New Roman, Calibri, Arial and Georgia including bold and italic faces. Fonts are not redistributed.

```sh
python -m pip install -r paper/requirements.txt
python -B paper/replay.py --out ../dropjudge-charts --figures
```

For all seven figures, obtain [STVD v1](https://doi.org/10.5281/zenodo.11468690) from the original distributor and point the command to the extracted validation folder containing images and labels. Only the six original members in [the file list](src/cases/Zenodo_members.json) are read. Its columns are archive path, SHA-256 of extracted contents, CRC-32 and compressed byte count. The script verifies file digests and reconstructs reference geometry locally. No online inference is required.

```sh
python -B paper/replay.py --out ../dropjudge-all --stvd-val "D:/STVD/val"
```

Figures 1 and 2A use cropped and annotated images from Kristina Telegraph and Christos Kyrkou (2024), Spatio-Temporal Vehicle Detection Dataset (STVD), v1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain this attribution. The three historical decisions in Figure 1 predate M1. The display file contains the answers and veto marks visible in that figure. Figure 2A uses two other disks in the first frame. Figure 2B uses UAVDT counts. There are no source photographs, per-query evaluation logs, individual reviewer forms, detector checkpoints or language-model weights here.

## Data and verification scope

- [HazyDet development](development/README.md) provides six fold summaries, the five-fold gate fitting code, an independent verification script and nine unit tests. The main command checks the published fold totals and within-image concordance.
- [Frozen comparisons](data/RRG12AB/04_Data/paired.tsv), [group counts](data/RRG12AB/04_Data/by_group.tsv) and [policy metrics](data/RRG12AB/04_Data/metrics.tsv) use source-specific denominators. The main scope is `frozen`. The two alternative EVD4UAV scopes update the labels of 79 targeted or all 119 audited regions while keeping policy decisions fixed. The audit was targeted and cannot estimate annotation error over the entire panel.
- [Lithuanian group counts](data/Lithuania/by_group.tsv) and [method totals](data/inputs/LT_five_methods.tsv) refer to 420 images, 7 acquisition groups and 10,080 queries. Group labels do not guarantee independent sites. The three additional paired comparisons cover Risk minus Score, one for each reference state.
- The replay recalculates 24 frozen contrasts for UAVDT and EVD4UAV and 3 for Lithuania, checks all 417 corresponding leave-one-group-out rows and verifies four pre-adjudication agreement statistics from [anonymous counts](data/RRG12AB/04_Data/audit_contingencies.tsv). Each contrast pools counts before division. Differences use percentage points. Percentiles use linear interpolation. The replay does not recompute every exploratory statistic or recover raw annotations.
- [Draws](draws/) contain 2,000 rows per sample. UAVDT and EVD4UAV use zero-based draw indices into the lexically sorted 20 and 13 groups. Lithuania uses multiplicities for L1–L7 as in NumPy default_rng(0).multinomial(7, [1/7]*7, 2000). A leave-one-group-out estimate keeps the original checks fixed.
- Table order is t1_panels, requests_main, t2_policies, t3_paired, stage, lt_external. Table 1 uses frozen panel summaries. The table text is specific to this version. The earlier-policy inputs and the random reach ranges concern historical comparisons or selection, without imputing unseen answers. The [file manifest](manifest.tsv) uses SHA-256 after CRLF-to-LF normalization and covers every other file in this directory.
- Full model execution depends on the [experiments](../docs/REPRODUCING.md), [historical environments](../docs/ENVIRONMENTS.md) and [external inputs](../docs/ARCHIVE_SCOPE.md). This package replays aggregates. It cannot reconstruct missing approvals, private references, raw decisions or model weights.

The [v1.0.0 DOI](https://doi.org/10.5281/zenodo.25710705) identifies the original source-only snapshot at commit `5a456b9a29903ea25071ceb3c305af94ae0ad850`. This paper directory was prepared after that release. Cite the release or commit actually used for the aggregate replay.
