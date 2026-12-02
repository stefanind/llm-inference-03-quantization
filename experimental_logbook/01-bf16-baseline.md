# BF16 baseline

[← Experimental logbook](README.md)

The November 9, 2026 comparison used the original Qwen2.5-0.5B weights in BF16 as the reference for quantization. It scored **14.097 perplexity** on WikiText-2 with **942.29 MiB** of persistent model tensors.

![BF16 prefill latency and decode throughput at both batch sizes and prompt lengths](figures/bf16.png)

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 20.74 | 52.45 | 998.11 |
| 1 | 512 | 22.67 | 51.18 | 1,114.55 |
| 4 | 128 | 22.46 | 203.17 | 1,114.55 |
| 4 | 512 | 44.72 | 202.46 | 1,580.81 |

BF16 had the lowest perplexity and fastest prefill and decode of the eight recorded variants. At a 128-token prompt, batch 4 delivered 3.9× the batch-1 decode throughput across the batch. Its peak allocation rose from 998.11 MiB to 1,114.55 MiB. Extending the batch-4 prompt to 512 tokens nearly doubled prefill time.

[Comparison data](data/comparison.csv) · [Benchmark methods](methods.md)
