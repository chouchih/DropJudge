# Archive coverage and exclusions

Code is byte-preserved where selected. Original input manifests and outputs
are not reconstructed, and directory snapshots are source-only. The
archive does not assert that all historical tasks can run from this checkout
alone. Use the custodian's original package when exact whole-package digest
verification is part of the protocol.

| Phase | What is here | What is not here |
| --- | --- | --- |
| RRG-05 / RRG-09 UAVDT | Fixed features and fold models; the HTTP-repaired RRG-09 launcher, renderer, prompt, parser, evaluation and test source | Per-image manifests, requests, responses, cached features, positions, labels, historical outputs |
| RRG-11 EVD4UAV | E0/E1 source and blinded selection; E1R review tools; E1C candidate-reference code only; E2 contracts and historical snapshots; E3 D1; E4 M1 and routing; E5 and the successful R2 transport/recovery source | Owner approvals, private reference data, historical stage receipts, rendered inputs, preserved prior-run ZIPs, runtime clones |
| RRG-12A | Teacher replay source for reviewer agreement verification, including Cohen's kappa; RRG-07 anonymous rendering source as a separately identified related stage | Exact RRG-12A material-generation and anonymous re-adjudication/association implementation was not located in the inspected packages; RRG-07 is not a substitute |
| RRG-12B | Fixed preparation, transport, lock checks and lock-based paired CPU analysis; original launch source archived separately | Prepared request tables, locked answers, confirmed scope tables, individual reviewer responses and evaluation labels |
| R5 Audit | Original verification code and two related review verifiers | Audit evidence files, reviewer workbooks, private membership and joins |
| RRG-13 Lithuania | Source cleaning and sampling code, C verification, D fixed D1 and three-route code, actual E GPU-settling recovery source, F proxy-reference/statistical replay and plotting source | All raw files, reviewed boxes, per-region reference and prediction tables, plots, teacher manuscript and nested evidence packages |

Also excluded: GPU weights or executable binaries, author approvals, login
material, shared personal files, caches, logs, virtual environments,
compressed delivery bundles, and unrelated experiments. Standalone
third-party source trees and their licensing-uncertain assets are not
included. Historical directories called `vendor` under the selected
experimental packages contain project wrappers and archived local
research adapters, not redistributed installations of vendor libraries.
No actual labels or sealed test contents were used for archive testing.

The [source manifest](SOURCE_MANIFEST.tsv) locates copied bytes. Its
prefixes are `workspace` (the original project workspace), `downloads`
(the operator downloads folder), `retained-stage` (a local previously
unpacked experiment), `local-existing-archive` (a local teacher-package
archive), and `custodian-code-only` (selected source members of an
independently held package). Text after `!` is a ZIP member path. Private
deployment paths and data are not needed to verify those archived bytes.

The Lithuania analysis uses candidate labels rather than claiming
independently verified strict negatives. Its group bootstrap and leave-one-
group checks describe sensitivity to recorded group composition. Same-
budget action or proxy-reference differences do not support claims of
general deployment effectiveness, zero false negatives, or known
independent sampling sites. Results remain in their frozen archives.
