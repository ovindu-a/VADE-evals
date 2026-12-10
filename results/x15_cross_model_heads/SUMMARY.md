# X15: cross-model entity-mover bottleneck

One row per (model, entity, attribute). Same rule-based procedure on every model (`methods/image_head_pipeline.py` stage 1 -> 2 -> 3); k90 is the concentration number.

| model | entity/attribute | handoff blocks | depth | window | image swap | k90 | k90 / all heads | null@k90 | top-8 heads |
|---|---|---|---|---|---|---|---|---|---|
| gemma-3-12b-it | flags/capital | 27-47 | 0.56-1.00 | 44-46 | 96.9% | not reached | -- | -- | `44.10 45.1 46.4 44.11 45.3 45.0 45.2 44.2` |
| gemma-3-12b-it | flags/language | 17-47 | 0.35-1.00 | 44-46 | 95.3% | not reached | -- | -- | `44.10 45.1 44.11 46.4 45.3 45.0 46.5 44.2` |
| pixtral-12b | flags/capital | 19-32 | 0.47-0.82 | 19-32 | 96.9% | not reached | -- | -- | `32.29 31.11 23.25 24.9 31.10 32.14 24.11 22.4` |
| pixtral-12b | flags/language | 18-31 | 0.45-0.80 | 18-31 | 98.4% | 32 | 2.5% | 0.0% | `18.20 31.11 23.25 19.22 19.21 24.9 28.13 22.4` |
