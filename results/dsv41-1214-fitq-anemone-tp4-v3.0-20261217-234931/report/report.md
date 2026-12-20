# LLM BENCHMARK REPORT


## Run Info

- **Run name**: dsv41-1214-fitq-anemone-tp4
- **Model**: DeepSeek-V4.1-Flash-1214
- **Hardware**: 4x NVIDIA CMP 170HX 64GB (EPYC 7532, PCIe Gen2 x16)
- **Backend**: Anemone v0.0.14-beta TP4_FITQ (CUDA 13.3/GCC 13.3 native build, 3.0bpw fitq-hybrid map)
- **Created**: 2026-12-17T23:52:01
- **Bench version**: 3.0

## Quality & Correctness

*Source: results/dsv41-1214-fitq-anemone-tp4-v3.0-20261217-234931/quality/comparison_20261217_235045.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Quality: 22/22 (100.0%)
  Throughput (sequential): 275.7 t/s
  Avg TTFT (prefill): 14.601s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  6.51s    6.5s
  PPLNS Mining Pool Bugs         3/3 PASS  10.85s   10.9s
  Payment System Bugs            4/4 PASS  15.98s   16.0s
  Stratum Protocol Bugs          5/5 PASS  29.69s   29.8s
  HiveOS Wrapper Creation        8/8 PASS  9.98s    10.0s
```

## Concurrency Scaling

*Source: results/dsv41-1214-fitq-anemone-tp4-v3.0-20261217-234931/parallel/parallel_benchmark_20261217_235201.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Sequential: 208.4 t/s (TTFT: 0.000s)

  Conc   Throughput   Per-Req    TTFT       p95 Lat
  -------------------------------------------------------
  1      45.0         45.0       0.044s     0.0s
  2      171.3        85.7       0.186s     0.3s
  4      199.6        49.9       3.151s     6.7s
  8      214.8        26.9       5.194s     11.2s
  16     207.8        13.0       6.939s     11.6s
  32     223.7        7.0        6.444s     14.2s ← peak
  64     196.6        3.1        7.966s     14.6s

  Peak: 223.7 t/s @ concurrency=32 (1.1x speedup)
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Quality Score | 22/22 (100%) |
| Avg TTFT (quality tests) | 14.601s |
| Sequential Throughput | 208.4 t/s |
| Peak Concurrent | 223.7 t/s @ C=32 |
| Speedup | 1.1x |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
