# Group-128 INT4, unpacked

[← Experimental logbook](README.md)

The November 9, 2026 run used one symmetric FP32 scale for every 128 input weights in each output row. Codes still occupy one byte each. Grouping narrows the set of weights that share the rounding step.

![Group-128 scaling improves INT4 perplexity and adds storage for the extra scales](figures/int4-group-unpacked.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 30.04 | 35.41 | 660.02 |
| 1 | 512 | 32.20 | 33.98 | 776.46 |
| 4 | 128 | 30.51 | 142.85 | 776.46 |
| 4 | 512 | 53.77 | 136.84 | 1,242.72 |

Grouping reduced perplexity from **30.719 to 19.207**, a 37% drop compared with per-channel INT4. The extra scales added **9.50 MiB** of persistent storage. Decode throughput fell in all four workloads, from 38.71 to 35.41 tokens/s in the batch-1, 128-token case.

[Comparison data](data/comparison.csv) · [Symmetric quantizer](../src/quantization_lab/quantizers/symmetric.py)
