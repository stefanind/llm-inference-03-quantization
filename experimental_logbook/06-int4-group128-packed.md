# Group-128 INT4, packed

[← Experimental logbook](README.md)

The November 9, 2026 run packed two adjacent INT4 codes into each unsigned byte. The codes and FP32 scales match the unpacked group-128 variant. Each forward unpacks the codes, reconstructs BF16 weights, and calls the same floating-point linear operation.

![Manual packing reduces persistent model storage from 611.7 to 441.1 MiB and reduces batch-1 decode throughput](figures/int4-group-packed.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 50.27 | 20.34 | 491.69 |
| 1 | 512 | 50.74 | 21.02 | 605.83 |
| 4 | 128 | 51.27 | 82.60 | 605.83 |
| 4 | 512 | 62.52 | 84.84 | 1,072.10 |

Lossless packing preserved **19.207 perplexity** and reduced total model storage by **170.63 MiB** (27.9%). This variant also had the lowest measured peak GPU allocation in all four workloads. In the batch-1, 128-token case, unpacking and reconstruction brought decode throughput down from **35.41 to 20.34 tokens/s** relative to the unpacked variant.

[Comparison data](data/comparison.csv) · [INT4 packing helpers](../src/quantization_lab/quantizers/packing.py)
