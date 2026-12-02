# Per-channel INT8

[← Experimental logbook](README.md)

The November 9, 2026 run assigned one symmetric FP32 scale to each output row of a projection. The INT8 code layout and BF16 reconstruction path match per-tensor INT8. An outlier therefore affects the rounding step for its own row.

![Per-channel INT8 closely matches BF16 perplexity and adds 1.16 MiB over per-tensor INT8](figures/int8-channel.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 27.81 | 38.95 | 650.52 |
| 1 | 512 | 28.79 | 38.95 | 766.96 |
| 4 | 128 | 28.46 | 155.73 | 766.96 |
| 4 | 512 | 53.74 | 146.53 | 1,233.22 |

Perplexity fell from **14.699 to 14.129** relative to per-tensor INT8, about 0.031 above BF16. The extra scales cost **1.16 MiB**, bringing the total to 602.20 MiB. Prefill means stayed close to the per-tensor run across all four cases, while relative decode throughput varied by workload.

[Comparison data](data/comparison.csv) · [Symmetric quantizer](../src/quantization_lab/quantizers/symmetric.py)
