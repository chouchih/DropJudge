# Statistical analysis index

- [RRG-09](../experiments/RRG09_UAVDT/rrg09.py): paired full-panel baselines,
  source-group resampling, leave-one-out and transition attribution.
- [RRG-05 historical feature transfer](../experiments/RRG05_UAVDT_Transfer/run_transfer.py):
  group metrics, bootstrap and leave-one-out for the frozen score transfer.
- [EVD4UAV candidate reference evaluation](../experiments/RRG11_EVD4UAV/E1C/code/evaluate_reference.py):
  offline reference-side evaluation; not part of the blind serving environment.
- [RRG-12AB review and statistical verification](../experiments/RRG12A_BlindReview/Teacher_Replay/05_Replay/verify.py):
  reconstruct agreement measures including Cohen's kappa from aggregated
  review tables, and recheck paired contrasts and leave-one-group-out rows.
- [RRG-12B final CPU evaluator](../experiments/RRG12B_EqualBudget/Final_CPU/evaluate.py)
  and [contrast implementation](../experiments/RRG12B_EqualBudget/Final_CPU/legacy/contrast12.py):
  verify locked responses, combine frozen actions, and compute paired
  budget comparisons and sensitivity checks.
- [Lithuania proxy reference and paired statistics](../experiments/RRG13_Lithuania/F_Reference_CPU/code/paired.py)
  and [final report replay](../experiments/RRG13_Lithuania/F_Report_Replay/reproduce.py).

Only code is archived. Real review sheets, crosswalks, reference labels,
action ledgers and derived per-region tables must remain in their
authorized custody locations. These evaluators are not run by the archive
checks.
