# Per-tensor INT8

[← Experimental logbook](README.md)

The November 9, 2026 run used one symmetric FP32 scale per projection weight matrix. The layer stores signed INT8 codes and reconstructs BF16 weights for each forward. This tests the storage and quality trade-off of the simplest manual quantizer.

![The BF16 baseline and per-tensor INT8 compared on WikiText-2 perplexity and persistent storage](figures/int8-tensor.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 27.81 | 38.82 | 649.44 |
| 1 | 512 | 28.47 | 39.55 | 765.88 |
| 4 | 128 | 29.18 | 151.69 | 765.88 |
| 4 | 512 | 53.65 | 154.93 | 1,232.14 |

Model storage fell **36.2%**, from 942.29 to 601.04 MiB. Perplexity rose from **14.097 to 14.699**, and decode throughput fell by 23–26% across the four workloads. The [matrix exercise](matrix-demo.md) shows how a single large weight can widen the rounding step for an entire tensor.

[Comparison data](data/comparison.csv) · [Symmetric quantizer](../src/quantization_lab/quantizers/symmetric.py)
