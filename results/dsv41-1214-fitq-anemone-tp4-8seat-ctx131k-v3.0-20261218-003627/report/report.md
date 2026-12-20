# LLM BENCHMARK REPORT


## Run Info

- **Run name**: dsv41-1214-fitq-anemone-tp4-8seat-ctx131k
- **Model**: DeepSeek-V4.1-Flash-1214
- **Hardware**: 4x NVIDIA CMP 170HX 64GB (EPYC 7532, PCIe Gen2 x16)
- **Backend**: Anemone v0.0.14-beta TP4_FITQ (CUDA 13.3/GCC 13.3 native build, 3.0bpw fitq-hybrid map, Engram 100% RAM)
- **Created**: 2026-12-18T00:40:57
- **Bench version**: 3.0

## Quality & Correctness

*Source: results/dsv41-1214-fitq-anemone-tp4-8seat-ctx131k-v3.0-20261218-003627/quality/comparison_20261218_003741.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Quality: 22/22 (100.0%)
  Throughput (sequential): 275.1 t/s
  Avg TTFT (prefill): 14.634s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  6.52s    6.5s
  PPLNS Mining Pool Bugs         3/3 PASS  10.90s   10.9s
  Payment System Bugs            4/4 PASS  16.01s   16.1s
  Stratum Protocol Bugs          5/5 PASS  29.76s   29.8s
  HiveOS Wrapper Creation        8/8 PASS  9.99s    10.0s
```

## Decode Rate (Prefill vs Decode Isolated)

*Source: results/dsv41-1214-fitq-anemone-tp4-8seat-ctx131k-v3.0-20261218-003627/decode/decode_rate_DeepSeek-V4.1-Flash-1214_20261218_003741.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Tag: bench
  GPU: NVIDIA RTX A4000
  Median decode rate: 83636.9 t/s
  Prefill scaling: 2.921s @ 500 tokens → 3.471s @ 6000 tokens
  Decode stable across context: Yes

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       2.921s    0.006s    82296.2 t/s
  2000      3.168s    0.006s    83517.9 t/s
  4000      3.168s    0.006s    83926.4 t/s
  6000      3.471s    0.006s    84807.2 t/s
```

## Concurrency Scaling

*Source: results/dsv41-1214-fitq-anemone-tp4-8seat-ctx131k-v3.0-20261218-003627/parallel/parallel_benchmark_20261218_004046.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Sequential: 207.9 t/s (TTFT: 0.000s)

  Conc   Throughput   Per-Req    TTFT       p95 Lat
  -------------------------------------------------------
  1      38.8         38.8       0.051s     0.1s
  2      224.8        112.4      0.139s     0.2s ← peak
  4      174.4        43.6       3.967s     7.7s
  8      183.5        22.9       6.381s     13.2s
  16     180.5        11.3       19.051s    33.5s
  32     188.2        5.9        18.849s    32.7s
  64     188.5        3.0        17.109s    33.2s

  Peak: 224.8 t/s @ concurrency=2 (1.1x speedup)
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Quality Score | 22/22 (100%) |
| Avg TTFT (quality tests) | 14.634s |
| Decode Rate (isolated) | 83636.9 t/s |
| TTFT @ min context | 2.921s |
| TTFT @ max context | 3.471s |
| Sequential Throughput | 207.9 t/s |
| Peak Concurrent | 224.8 t/s @ C=2 |
| Speedup | 1.1x |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
