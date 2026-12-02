# Methods and reproduction

[← Experimental logbook](README.md)

## Benchmark setup

The GPU measurements use Qwen2.5-0.5B on an NVIDIA GeForce RTX 3090 with BF16 compute and PyTorch SDPA attention. The recorded environment is Python 3.12.3, PyTorch 2.9.1+cu128, CUDA 12.8, Transformers 5.22.2, and Datasets 5.2.0. The TorchAO and GPTQ runs record TorchAO 0.15.0 and eager execution. Quantized runs replace 168 linear projections inside the Transformer blocks and retain the original embeddings, normalization layers, tied output head, and any biases.

WikiText-2 raw test rows are joined with two newlines and tokenized without special tokens. Perplexity uses pooled token cross-entropy with a 512-token context and stride 256. Every token after the initial token is scored once. Benchmarks use disjoint, equally spaced prompts from the same test prefix. GPTQ draws its calibration chunks from the training split.

| Preset | Evaluation input / scored tokens | Batch sizes | Prompt tokens | New tokens | Prompts per length | Measured batches per workload |
| --- | ---: | --- | --- | ---: | ---: | --- |
| [Smoke](../configs/smoke.json) | 8,192 / 8,191 | 1 | 128 | 32 | 4 | 12 |
| [Comparison](../configs/comparison.json) | 65,536 / 65,535 | 1, 4 | 128, 512 | 32 | 16 | 48 at batch 1, 12 at batch 4 |

Each workload uses one warmup batch and three measured passes. Tokenization and device transfer precede the timer. Each batch starts with a fresh KV cache, uses greedy selection, and generates the full requested token count.

## Metrics

| Metric | Definition |
| --- | --- |
| Perplexity | Exponential of mean negative log-likelihood per scored token. Lower is better. |
| Persistent model storage | Unique parameter and buffer storage, counting tied weights once. Includes physical quantized codes, scales, and any kernel padding. Excludes the KV cache. |
| Mean prefill latency | Synchronized wall time for a full-prompt forward and first-token selection, averaged across measured batches. |
| Decode throughput | Total tokens from the remaining 31 decode steps across the batch divided by their total synchronized wall time. |
| Peak GPU allocation | Largest PyTorch allocation peak across the measured batches. Includes the model, inputs, KV cache, and temporary tensors. Excludes unused allocator reservations and allocations outside PyTorch. |

MiB means 1,048,576 bytes. The latency figures describe the benchmark's eager model forwards on a single GPU.

## Provenance

The BF16 baseline and five manual quantizers are from the November 9, 2026 comparison, `results/20261109T223126951211Z-comparison`. Its 24 summary rows are included in the [eight-variant export](data/comparison.csv), along with eight rows from the two standalone runs on November 10. The later runs used the same recorded GPU model, BF16 precision, core library versions, seed, evaluation settings, evaluation token hash, workloads, and prompt IDs. The 32 rows agree with 960 raw timing records.

The November 9 model commit is unrecorded. The November 10 TorchAO and GPTQ reports both record `060db6499f32faf8b98477b0a26969ef7d8b9987`. Comparisons between dates are historical, with that checkpoint uncertainty.

The [smoke export](data/smoke.csv) comes from `results/20261109T222636212106Z-comparison`. Its six rows agree with 72 raw timing records. The smoke test token SHA-256 is `62fac9978188405c124bad80d0c36b988c66c164b20b65e668f8bc1bd4859c75`. The comparison token SHA-256 is `7efcd1ecacd2e25f5eb8f0757e2ea0f4afd518c884336773d353135aacec9387`. Both record WikiText-2 test fingerprint `a46124b21ac53738`.

The CSVs retain the measured values and list original run folders relative to the repository root. Generated run folders are local outputs ignored by Git.

## Reproduce a run

Install the project using the [root README](../README.md#quick-start). The full comparison runs each variant in a fresh process, checks TorchAO kernel support before starting, and pins the model commit resolved by the baseline child. The comparison validates each run against the shared settings and inputs before adding its rows. For a repeatable future comparison, set the desired dataset commit in the preset's `dataset.revision`.

```bash
python -m quantization_lab compare --config configs/comparison.json
python -m quantization_lab run --config configs/smoke.json --variant int4_group128_packed
python -m quantization_lab run --config configs/smoke.json --variant baseline --device cpu --dtype float32
```

To redraw the four plots on CPU, pass the original comparison folder to `plot`.

```bash
python -m quantization_lab plot results/<timestamp>-comparison
```

Run reports contain the effective settings in `config.json`, runtime and input metadata in `environment.json`, perplexity in `evaluation.json`, individual batch timings in `measurements.jsonl`, and workload aggregates in `summary.csv`. A comparison adds `comparison.csv` and `plots/`. Out-of-memory workloads are recorded with an `oom` status and empty timing fields.

## Decode profiling

The [profiling preset](../configs/profile.json) pins the November 10 model revision and selects batch 1, one 128-token prompt, and 32 generated tokens. It takes three ordinary measurements after two warmups, then profiles eight single-token decode forwards from a fresh, prefilled KV cache. The capture includes greedy token selection. No saved RTX 3090 decode traces were available for this logbook.

```bash
python -m quantization_lab profile --config configs/profile.json --variant baseline
python -m quantization_lab profile --config configs/profile.json --variant torchao_int4_group128
```

The profile commands write `summary.csv` for the unprofiled workload and `profile/operators.txt` and `profile/trace.json` for the diagnostic capture. The operator table reports CPU and GPU self time. The trace lets you inspect kernel duration and gaps between GPU kernels alongside the CPU activity. CUDA tracing requires CUPTI support.
