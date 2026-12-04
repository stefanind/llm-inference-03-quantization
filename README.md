# Quantization Lab

A weight-only quantization lab for Qwen2.5-0.5B on a Colab T4. The benchmark compares an FP16 baseline with five manual INT8 and INT4 variants and calibrated GPTQ. It measures WikiText-2 perplexity, persistent model storage, prefill latency, decode throughput, and peak GPU allocation.

## Colab setup

Use Python 3.11 or newer. In Colab, select a T4 GPU runtime and confirm the device with `nvidia-smi`. From the repository directory, run the installation commands in a `%%bash` cell.

```bash
python -m venv --without-pip /content/quantization-lab-venv
python -m pip --python /content/quantization-lab-venv install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip --python /content/quantization-lab-venv install -e .
```

## Run the benchmarks

Run the baseline smoke test first. The first model run downloads Qwen2.5-0.5B and WikiText-2 from Hugging Face. Use a separate `%%bash` cell for the full comparison after the smoke test completes.

```bash
/content/quantization-lab-venv/bin/python -m quantization_lab run --config configs/smoke.json
/content/quantization-lab-venv/bin/python -m quantization_lab compare --config configs/comparison.json
```

| Preset | WikiText-2 scored tokens | Batch sizes | Prompt tokens | New tokens |
| --- | ---: | --- | --- | ---: |
| [Smoke](configs/smoke.json) | 8,191 | 1 | 128 | 32 |
| [Comparison](configs/comparison.json) | 65,535 | 1, 4 | 128, 512 | 32 |

The comparison runs each variant in a fresh process, pins the model revision resolved by the baseline, and validates shared settings and evaluation inputs. Set `dataset.revision` to an exact dataset commit to reproduce the input sample across sessions. GPTQ calibrates on the training split and evaluates on the test split.

Prefill timing includes full-prompt processing and selection of the first token. Decode throughput counts the remaining tokens generated with the KV cache. Persistent storage counts each parameter or buffer allocation once, including tied weights. Peak GPU allocation includes temporary tensors and the KV cache.

Each run saves its effective config, environment, evaluation, and raw timings under `results/`. The comparison also saves `comparison.csv` and four plots. Download the outputs before the Colab runtime ends.

## Profile decode

The profiling preset measures one batch-1 workload and then captures eight cached decode steps. Use `summary.csv` for throughput and the operator table and trace in `profile/` to diagnose costs. CUDA tracing requires CUPTI.

```bash
/content/quantization-lab-venv/bin/python -m quantization_lab profile --config configs/profile.json --variant baseline
/content/quantization-lab-venv/bin/python -m quantization_lab profile --config configs/profile.json --variant int4_group128_packed
```

## Offline checks

The matrix demo and unit tests run on CPU after installation. Use the Python executable from your virtual environment.

```bash
python -m quantization_lab demo
python -m unittest discover -s tests -v
```

## Repository layout

- [`src/quantization_lab/`](src/quantization_lab/) contains the quantizers, evaluation, and benchmark runner.
- [`configs/`](configs/) contains the smoke, comparison, and profiling presets.
- [`tests/`](tests/) covers quantization, evaluation, benchmarking, plotting, and profiling.
