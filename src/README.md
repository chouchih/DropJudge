# Core source index

The versioned phase directories are authoritative. No duplicate import layer
is introduced because historical module paths and frozen manifests differ.

| Component | Archived source |
| --- | --- |
| Detection and invalid-box policy | [E3 D1 historical exporters and scorer](../experiments/RRG11_EVD4UAV/E3_D1/historical/), [LT host copy](../experiments/RRG13_Lithuania/D_D1_Routes/historical/) |
| Pixel views and geometry | [Original dependency snapshots](../experiments/RRG11_EVD4UAV/E2/archived/d1/dependencies/), [LT Code2 views](../experiments/RRG13_Lithuania/D_D1_Routes/dropjudge_code2/) |
| Detector and image features | [RRG-05 feature contract](../experiments/RRG05_UAVDT_Transfer/feature_contract.py), [transfer and five-fold scoring](../experiments/RRG05_UAVDT_Transfer/run_transfer.py) |
| Original router and M1 risk | [E4 route evaluator](../experiments/RRG11_EVD4UAV/E4/route_eval.py), [its frozen router and models](../experiments/RRG11_EVD4UAV/E4/frozen/) |
| Three-route comparator | [LT Original / Score / Risk](../experiments/RRG13_Lithuania/D_D1_Routes/code/routes.py) |
| Qwen request, parse and fusion | [RRG-09 frozen core](../experiments/RRG09_UAVDT/frozen/), [E5 transport](../experiments/RRG11_EVD4UAV/E5/transport.py), [LT replay](../experiments/RRG13_Lithuania/E_Qwen_Recovery/execute.py) |
| Reference and paired evaluation | [Evaluation index](../analysis/README.md) |
