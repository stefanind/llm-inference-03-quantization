# TorchAO group-128 INT4

[← Experimental logbook](README.md)

The November 10, 2026 standalone run used TorchAO 0.15.0's tiled group-128 INT4 format, asymmetric codes, BF16 quantization parameters, and BF16 activations. Input widths of 896 and 4,864 were padded to 1,024 and 5,120. The runtime check recorded **336 packed matrix operations** across one prefill and one cached decode forward (168 per forward).

![TorchAO, BF16, and manual packed INT4 prefill and decode across four workloads](figures/torchao.png)

In the chart, B is batch size and P is prompt length in tokens.

| Batch | Prompt tokens | Mean prefill (ms) | Decode (tokens/s) | Peak GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 36.24 | 28.41 | 522.14 |
| 1 | 512 | 39.27 | 26.90 | 638.58 |
| 4 | 128 | 39.18 | 112.30 | 638.58 |
| 4 | 512 | 121.36 | 107.48 | 1,104.84 |

TorchAO recorded **18.593 perplexity** and **462.20 MiB** of persistent storage, compared with 19.207 and 441.08 MiB for manual packed INT4. Decode was faster than manual packing in all four workloads. At batch 1 with a 128-token prompt, the rates were **28.41** tokens/s for TorchAO, **20.34** for manual packing, and **52.45** for BF16. At batch 4 with a 512-token prompt, TorchAO had the slowest prefill of all eight variants, at **121.36 ms**.

This comparison includes differences in quantization parameters, layout, padding, and execution. The kernel check confirms dispatch. Attributing the observed slowdown versus BF16 would require the [decode profile](methods.md#decode-profiling).

[Comparison data](data/comparison.csv) · [TorchAO adapter](../src/quantization_lab/quantizers/torchao_int4.py)
