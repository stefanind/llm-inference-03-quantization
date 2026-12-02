# CPU matrix demo

[← Experimental logbook](README.md)

This exercise isolates rounding error from model and GPU behavior. The CPU demo uses seed 0 to draw a 64 × 256 FP32 weight matrix and eight fixed input vectors. The second case changes one weight to 10.0 and reuses the same inputs.

![Two logarithmic plots show weight and output error for ordinary and outlier matrices](figures/matrix-demo.png)

| Variant | Scales | Code + scale bytes | Weight MSE, ordinary | Weight MSE, outlier | Output MSE, ordinary | Output MSE, outlier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-tensor INT8 | 1 | 16,388 | 9.78e−7 | 5.18e−4 | 2.49e−4 | 1.37e−1 |
| Per-channel INT8 | 64 | 16,640 | 4.95e−7 | 8.87e−6 | 1.46e−4 | 1.78e−3 |
| Per-channel INT4, unpacked | 64 | 16,640 | 1.61e−4 | 2.91e−4 | 4.58e−2 | 6.64e−2 |
| Group-128 INT4, unpacked | 128 | 16,896 | 1.39e−4 | 2.04e−4 | 3.99e−2 | 7.64e−2 |
| Group-128 INT4, packed | 128 | 8,704 | 1.39e−4 | 2.04e−4 | 3.99e−2 | 7.64e−2 |

With an outlier, per-channel INT8 had about 58× lower weight MSE and 77× lower output MSE than per-tensor INT8. Grouping reduced INT4 weight MSE in both cases, but output MSE rose from 0.0664 to 0.0764 on the fixed outlier inputs. The input vectors determine how individual weight errors combine in the output.

Packing kept both error measurements identical in both cases. It halved the code bytes from 16,384 to 8,192 and kept the 512 bytes of group scales. The original FP32 weight matrix occupies 65,536 bytes.

```bash
python -m quantization_lab demo
```

[Demo output](data/matrix-demo.json) · [Demo implementation](../src/quantization_lab/quantizers/symmetric.py)
