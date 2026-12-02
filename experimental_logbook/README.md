# Experimental logbook

The experiments use Qwen2.5-0.5B to measure how weight precision, scale granularity, calibration, and kernel choice affect quality, storage, and inference on an RTX 3090. Each variant entry records its setup and all four measured workloads.

## Results at a glance

![Bar charts comparing WikiText-2 perplexity and persistent model storage across eight quantization variants](figures/quality_and_storage.png)

| Experiment | Perplexity ↓ | Model MiB ↓ | Decode tokens/s ↑ |
| --- | ---: | ---: | ---: |
| [BF16 baseline](01-bf16-baseline.md) | 14.097 | 942.29 | 52.45 |
| [Per-tensor INT8](02-int8-per-tensor.md) | 14.699 | 601.04 | 38.82 |
| [Per-channel INT8](03-int8-per-channel.md) | 14.129 | 602.20 | 38.95 |
| [Per-channel INT4, unpacked](04-int4-per-channel.md) | 30.719 | 602.20 | 38.71 |
| [Group-128 INT4, unpacked](05-int4-group128-unpacked.md) | 19.207 | 611.71 | 35.41 |
| [Group-128 INT4, packed](06-int4-group128-packed.md) | 19.207 | 441.08 | 20.34 |
| [TorchAO group-128 INT4](07-torchao-int4.md) | 18.593 | 462.20 | 28.41 |
| [GPTQ group-128 INT4](08-gptq-int4.md) | 15.609 | 441.08 | 19.00 |

Perplexity uses 65,535 scored WikiText-2 test tokens. The decode column shows batch 1, a 128-token prompt, and 32 generated tokens. See the full [prefill](figures/prefill.png), [decode](figures/decode.png), and [peak GPU allocation](figures/peak_memory.png) charts for all four workloads.

- **Quality and storage.** Per-channel INT8 raised perplexity by about 0.031 relative to BF16 with 36% less persistent storage. GPTQ gave the lowest perplexity among the INT4 variants and tied for the smallest model at 441.08 MiB.
- **Speed.** BF16 had the fastest prefill and decode across all four workloads. TorchAO decoded 27–40% faster than manual packed INT4, with the largest gain at batch 1 and a 128-token prompt.
- **Peak GPU allocation.** Manual packed INT4 had the lowest peak across all four workloads. At batch 1 and a 128-token prompt it peaked at 491.69 MiB, roughly half the BF16 baseline's 998.11 MiB.

The eight-variant view combines the November 9, 2026 comparison and two November 10 standalone runs. The model commit for November 9 is unknown, so cross-date comparisons carry that uncertainty. See [methods and reproduction](methods.md) and the [comparison CSV](data/comparison.csv).

## Additional experiments

- [CPU matrix demo](matrix-demo.md) measures how a single outlier affects numerical error and shows how packing changes code storage.
- [GPU smoke comparison](gpu-smoke.md) exercises six variants on a smaller test prefix and a single benchmark workload.

[← Repository README](../README.md)
