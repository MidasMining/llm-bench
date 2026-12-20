# LLM BENCHMARK REPORT


## Run Info

- **Run name**: v100-qwen38-flashnext-iq2xs-strata-128k
- **Model**: qwen3.8-flash-next-iq2_xs
- **Hardware**: Tesla V100 SXM2 32GB (sm_70)
- **Backend**: Strata 0.1.35 experimental SM60 build
- **Created**: 2026-10-02T12:46:14
- **Bench version**: 3.0

## Quality & Correctness

*Source: results/v100-qwen38-flashnext-iq2xs-strata-128k-v3.0-20261002-123655/quality/comparison_20261002_124312.json*

```
  Model: qwen3.8-flash-next-iq2_xs
  Quality: 21/22 (95.5%)
  Throughput (sequential): 95.3 t/s
  Avg TTFT (prefill): 75.090s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  73.27s   73.3s
  PPLNS Mining Pool Bugs         3/3 PASS  88.93s   89.0s
  Payment System Bugs            4/4 PASS  94.60s   94.6s
  Stratum Protocol Bugs          5/5 PASS  59.67s   59.7s
  HiveOS Wrapper Creation        7/8 FAIL  58.98s   59.0s
```

## Decode Rate (Prefill vs Decode Isolated)

*Source: results/v100-qwen38-flashnext-iq2xs-strata-128k-v3.0-20261002-123655/decode/decode_rate_qwen3.8-flash-next-iq2_xs_20261002_124312.json*

```
  Model: qwen3.8-flash-next-iq2_xs
  Tag: bench
  GPU: Tesla PG503-216
  Median decode rate: 131543.1 t/s
  Prefill scaling: 7.631s @ 500 tokens → 7.806s @ 6000 tokens
  Decode stable across context: Yes

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       7.631s    0.004s    126409.2 t/s
  2000      7.861s    0.004s    131939.6 t/s
  4000      7.823s    0.004s    135475.3 t/s
  6000      7.806s    0.004s    132348.4 t/s
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Quality Score | 21/22 (95%) |
| Avg TTFT (quality tests) | 75.090s |
| Decode Rate (isolated) | 131543.1 t/s |
| TTFT @ min context | 7.631s |
| TTFT @ max context | 7.806s |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
