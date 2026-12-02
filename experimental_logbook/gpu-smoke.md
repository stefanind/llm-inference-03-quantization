# GPU smoke comparison

[← Experimental logbook](README.md)

The November 9, 2026 smoke run checked BF16 and the five manual quantizers on an RTX 3090. It scored 8,191 WikiText-2 targets and measured batch 1 with a 128-token prompt and 32 generated tokens. Each variant ran four prompts three times after warmup.

![Smoke-run perplexity and decode throughput for the BF16 baseline and five manual quantizers](figures/smoke.png)

| Variant | Perplexity | Model MiB | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 baseline | 16.792 | 942.29 | 20.70 | 54.39 | 998.11 |
| Per-tensor INT8 | 17.503 | 601.04 | 29.39 | 37.93 | 649.44 |
| Per-channel INT8 | 16.807 | 602.20 | 29.40 | 35.64 | 650.52 |
| Per-channel INT4, unpacked | 38.113 | 602.20 | 28.68 | 36.89 | 650.52 |
| Group-128 INT4, unpacked | 22.638 | 611.71 | 32.83 | 32.84 | 660.02 |
| Group-128 INT4, packed | 22.638 | 441.08 | 51.10 | 20.17 | 491.69 |

All six variants completed. Per-channel INT8 was closest to BF16 perplexity, and packing preserved the unpacked group-128 perplexity with lower persistent storage and decode throughput. Use the [full comparison](README.md#results-at-a-glance) for the larger test prefix and four workload shapes. Each perplexity applies to the test prefix used in its run.

[Smoke data](data/smoke.csv) · [Smoke preset](../configs/smoke.json) · [Benchmark methods](methods.md)
