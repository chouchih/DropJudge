# Frozen configuration index

Configuration files stay with the code that reads them.

- [RRG-09 protocol](../experiments/RRG09_UAVDT/PROTOCOL.json) and
  [Qwen S-V prompt and schema](../experiments/RRG09_UAVDT/frozen/FROZEN_S_CONTRACT.json).
- [D1 checkpoint and dependency identities](../experiments/RRG13_Lithuania/D_D1_Routes/inputs/D1_SUCCESSFUL_IDENTITY.json)
  and [LT detection configuration](../experiments/RRG13_Lithuania/D_D1_Routes/code/common.py).
- [M1 fold parameters](../experiments/RRG11_EVD4UAV/E4/frozen/source_models.json),
  [Router parameters](../experiments/RRG11_EVD4UAV/E4/frozen/router.json) and
  [E11 protocol](../experiments/RRG11_EVD4UAV/E4/contracts/PROTOCOL_E11.json).
- [Qwen upstream file metadata](../experiments/RRG13_Lithuania/E_Qwen_Recovery/frozen/OFFICIAL_MODEL_METADATA.json),
  [successful-run identity](../experiments/RRG13_Lithuania/E_Qwen_Recovery/frozen/QWEN_SUCCESSFUL_RUN_IDENTITY.json)
  and [historical invocation](../experiments/RRG13_Lithuania/E_Qwen_Recovery/frozen/UAVDT_ACTUAL_LAUNCH.json).
- [RRG-12B frozen analysis protocol](../experiments/RRG12B_EqualBudget/Final_CPU/legacy/protocol.json)
  and [task-budget summary](../experiments/RRG12B_EqualBudget/Inference/lock.json).

Panel identity summaries include byte digests, not the bound frame tables
or labels. Preserve unpublished approval metadata separately. Historical
filesystem paths document the original setup; they are not connection
credentials or generally valid deployment paths.
