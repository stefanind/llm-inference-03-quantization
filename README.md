# Quantization Lab

A small, reproducible lab for weight-only quantization of Qwen2.5-0.5B. It compares a BF16 baseline with manual INT8 and INT4, calibrated GPTQ, and TorchAO's packed INT4 kernel. The benchmark measures WikiText-2 perplexity, persistent model storage, prefill latency, decode throughput, and peak GPU allocation.

## Results

On an RTX 3090, per-channel INT8 reduced persistent model storage from 942 to 602 MiB while keeping perplexity close to BF16 (14.129 vs. 14.097). GPTQ lowered packed INT4 perplexity from 19.207 to 15.609 at the same 441 MiB. BF16 had the fastest prefill and decode across all four workloads.

See the [experimental logbook](experimental_logbook/README.md) for plots, per-variant results, and measurement details.

## Quick start

Use Python 3.11 or newer. For GPU runs on Linux or WSL, install the pinned CUDA 12.8 build of PyTorch in your environment. A RunPod image with PyTorch 2.9.1 and CUDA 12.8 can use its existing installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

The matrix demo and unit tests run offline on CPU after installation.

```bash
python -m quantization_lab demo
python -m unittest discover -s tests -v
```

## Run the benchmarks

The supplied model presets use CUDA and BF16. The full comparison also needs an Ampere or newer NVIDIA GPU for TorchAO. The first model run downloads Qwen2.5-0.5B and WikiText-2 from Hugging Face.

```bash
python -m quantization_lab run --config configs/smoke.json --variant int8_per_channel
python -m quantization_lab compare --config configs/comparison.json
```

Each run writes its configuration, evaluation, and timing data under `results/`. The full comparison adds a combined CSV and four PNG plots. See [Methods and reproduction](experimental_logbook/methods.md) for CPU overrides, decode profiling, and report formats.

## Repository layout

- [`src/quantization_lab/`](src/quantization_lab/) contains the quantizers, evaluation, and benchmark runner.
- [`configs/`](configs/) contains the smoke, comparison, and profiling presets.
- [`experimental_logbook/`](experimental_logbook/) contains the recorded experiments, figures, and summary data.
- [`tests/`](tests/) covers quantization, evaluation, benchmarking, plotting, and profiling.
