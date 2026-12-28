# Historical environment profiles

| Profile | Observed versions |
| --- | --- |
| D1 host and M1 CPU | Python 3.12.3, Pillow 13.0.0, NumPy 2.3.5, OpenCV 5.0.0, Torch 2.9.0, Ultralytics 8.4.203 |
| Qwen R2 serving | Python 3.12.3, NumPy 2.2.6, Numba 0.61.2, vLLM 0.12.0, Triton 3.5.0, Torch 2.9.0+cu128 on the recorded CUDA host |
| RRG-13F frozen CPU report replay | Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 (reported by the original package); Matplotlib for figures |

Keep the D1/M1 environment separate from the Qwen serving environment.
The runtime archive includes a recovery implementation because the
observed Numba version rejects NumPy 2.3.x. The successful serving setup
also used matching Python 3.12.3 development headers for Triton. Do not
assume that replacing an installation or installing the latest package
reproduces either profile. Archive-only tests on other locally available
versions do not establish byte-equivalent rendering.

## Weights

- D1: the original experiment checkpoint `best.pt`, SHA-256
  `88fc906bfa1fb77f3e027f1ba6914d5b716e230f546ecee2d0a04b6e48d0a304`.
  Use the authorized experiment custodian as the retrieval source.
  The [checkpoint identity](../experiments/RRG13_Lithuania/D_D1_Routes/inputs/D1_SUCCESSFUL_IDENTITY.json)
  records dependencies.
- Qwen: [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b),
  exact revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
  Compare each shard and supporting file against the
  [recorded manifest](../experiments/RRG09_UAVDT/frozen/OFFICIAL_MODEL_METADATA.json).
  No weights are in this archive.
- The [small source model set](../experiments/RRG11_EVD4UAV/E4/frozen/source_models.json)
  is already-fitted project data. It contains only documented feature names,
  coefficients, scaler statistics, thresholds, fold identifiers, fitting
  status and aggregate counts. It is not a sample cache.
