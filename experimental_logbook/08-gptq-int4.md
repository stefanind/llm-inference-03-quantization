# GPTQ group-128 INT4

[← Experimental logbook](README.md)

The November 10, 2026 standalone run used 128 disjoint 512-token WikiText-2 training chunks sampled with seed 0. GPTQ used the calibration activations and 1% damping to compensate for rounding error. It kept the original group-128 scales, symmetric INT4 code range, packing, and BF16 reconstruction path of the rounded variant.

![GPTQ improves perplexity over rounded INT4 at the same persistent model size](figures/gptq.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 52.76 | 19.00 | 513.66 |
| 1 | 512 | 52.40 | 20.44 | 627.49 |
| 4 | 128 | 53.87 | 77.06 | 627.49 |
| 4 | 512 | 61.95 | 84.90 | 1,093.75 |

GPTQ gave the best INT4 perplexity at **15.609**, an 18.7% reduction from rounded packed INT4's 19.207 at the same **441.08 MiB**. Decode throughput was in the same range as manual packing across the tested workloads. GPTQ's recorded peak allocation was about 22 MiB higher in each workload. The benchmark measures inference after calibration.

[Comparison data](data/comparison.csv) · [GPTQ implementation](../src/quantization_lab/quantizers/gptq.py)
