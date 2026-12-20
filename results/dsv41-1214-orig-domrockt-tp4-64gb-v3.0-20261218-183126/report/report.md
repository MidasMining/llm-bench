# LLM BENCHMARK REPORT


## Run Info

- **Run name**: dsv41-1214-orig-domrockt-tp4-64gb
- **Model**: deepseek-v4.1-flash
- **Hardware**: 4x NVIDIA CMP 170HX 64GB (EPYC 7532, PCIe Gen2 x16)
- **Backend**: domrockt/dsv41-sm80-hostkv 81c22b9 on canoziia vllm-sm80 (vLLM 0.35-era, official MXFP4/FP8 weights, --cpu-offload-gb=16, HOST_KV=1, RESIDENT_TOKENS=672000)
- **Created**: 2026-12-18T19:39:06
- **Bench version**: 3.0

## Quality & Correctness

*Source: results/dsv41-1214-orig-domrockt-tp4-64gb-v3.0-20261218-183126/quality/comparison_20261218_185217.json*

```
  Model: deepseek-v4.1-flash
  Quality: 22/22 (100.0%)
  Throughput (sequential): 16.5 t/s
  Avg TTFT (prefill): 5.046s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  6.83s    97.4s
  PPLNS Mining Pool Bugs         3/3 PASS  4.36s    177.0s
  Payment System Bugs            4/4 PASS  4.31s    292.5s
  Stratum Protocol Bugs          5/5 PASS  5.14s    485.3s
  HiveOS Wrapper Creation        8/8 PASS  4.59s    196.1s
```

## Decode Rate (Prefill vs Decode Isolated)

*Source: results/dsv41-1214-orig-domrockt-tp4-64gb-v3.0-20261218-183126/decode/decode_rate_deepseek-v4.1-flash_20261218_185218.json*

```
  Model: deepseek-v4.1-flash
  Tag: bench
  GPU: NVIDIA RTX A4000
  Median decode rate: 5.5 t/s
  Prefill scaling: 2.315s @ 500 tokens → 2.322s @ 6000 tokens
  Decode stable across context: No

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       2.315s    86.393s    5.8 t/s
  2000      2.986s    104.267s    4.8 t/s
  4000      2.541s    102.641s    4.9 t/s
  6000      2.322s    75.642s    6.6 t/s
```

## Concurrency Scaling

*Source: results/dsv41-1214-orig-domrockt-tp4-64gb-v3.0-20261218-183126/parallel/parallel_benchmark_20261218_193736.json*

```
  Model: deepseek-v4.1-flash
  Sequential: 11.6 t/s (TTFT: 0.000s)

  Conc   Throughput   Per-Req    TTFT       p95 Lat
  -------------------------------------------------------
  1      3.3          3.3        4.049s     5.4s
  2      10.6         5.3        1.701s     13.7s
  4      14.1         3.5        4.062s     101.1s
  8      19.6         2.5        4.396s     132.1s
  16     30.8         1.9        3.647s     205.6s ← peak
  32     20.0         0.6        23.955s    273.9s
  64     14.9         0.2        18.708s    290.4s

  Peak: 30.8 t/s @ concurrency=16 (2.7x speedup)
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Quality Score | 22/22 (100%) |
| Avg TTFT (quality tests) | 5.046s |
| Decode Rate (isolated) | 5.5 t/s |
| TTFT @ min context | 2.315s |
| TTFT @ max context | 2.322s |
| Sequential Throughput | 11.6 t/s |
| Peak Concurrent | 30.8 t/s @ C=16 |
| Speedup | 2.7x |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
