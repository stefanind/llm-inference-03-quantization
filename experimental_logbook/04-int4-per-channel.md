# Per-channel INT4, unpacked

[← Experimental logbook](README.md)

The November 9, 2026 run kept one symmetric FP32 scale per output row and restricted each weight code to the INT4 range of −7 to 7. Each code still occupies one signed byte. This isolates the effect of reducing code precision with the same scale granularity and storage layout as per-channel INT8.

![Unpacked per-channel INT4 and per-channel INT8 use the same storage, with much higher perplexity for INT4](figures/int4-channel.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 27.67 | 38.71 | 650.52 |
| 1 | 512 | 28.94 | 39.11 | 766.96 |
| 4 | 128 | 29.33 | 151.11 | 766.96 |
| 4 | 512 | 53.72 | 152.91 | 1,233.22 |

Perplexity rose from **14.129 to 30.719** compared with per-channel INT8. Both used **602.20 MiB** of persistent model storage and had identical recorded peak allocations for each workload. The mean prefill times were within a millisecond of each other across all four workloads.

[Comparison data](data/comparison.csv) · [Symmetric quantizer](../src/quantization_lab/quantizers/symmetric.py)
