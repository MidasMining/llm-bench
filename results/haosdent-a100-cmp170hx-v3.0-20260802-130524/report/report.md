# LLM BENCHMARK REPORT


## Run Info

- **Run name**: haosdent-a100-cmp170hx
- **Model**: dsv4-flash-reap-k160
- **Hardware**: 2x CMP 170HX (GA100/SM80, unlocked 64GB, PCIe Gen2 x4, no P2P)
- **Backend**: vllm 0.23.1rc1.dev1807+gf8ea5bb16 (haosdent dsv4-flash-a100)
- **Created**: 2026-08-02T13:14:02
- **Bench version**: 3.0

## Quality & Correctness

*Source: results/haosdent-a100-cmp170hx-v3.0-20260802-130524/quality/comparison_20260802_131124.json*

```
  Model: dsv4-flash-reap-k160
  Quality: 19/22 (86.4%)
  Throughput (sequential): 54.3 t/s
  Avg TTFT (prefill): 1.065s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  0.70s    19.4s
  PPLNS Mining Pool Bugs         3/3 PASS  1.18s    66.9s
  Payment System Bugs            4/4 PASS  1.13s    64.0s
  Stratum Protocol Bugs          5/5 PASS  1.83s    60.6s
  HiveOS Wrapper Creation        5/8 FAIL  0.49s    148.2s
```

## Decode Rate (Prefill vs Decode Isolated)

*Source: results/haosdent-a100-cmp170hx-v3.0-20260802-130524/decode/decode_rate_dsv4-flash-reap-k160_20260802_131124.json*

```
  Model: dsv4-flash-reap-k160
  Tag: bench
  GPU: NVIDIA Graphics Device
  Median decode rate: 41.1 t/s
  Prefill scaling: 0.436s @ 500 tokens → 5.882s @ 16000 tokens
  Decode stable across context: No

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       0.436s    10.967s    45.5 t/s
  2000      1.014s    12.200s    40.9 t/s
  6000      2.555s    12.651s    39.5 t/s
  16000     5.882s    12.928s    38.6 t/s
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Quality Score | 19/22 (86%) |
| Avg TTFT (quality tests) | 1.065s |
| Decode Rate (isolated) | 41.1 t/s |
| TTFT @ min context | 0.436s |
| TTFT @ max context | 5.882s |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
