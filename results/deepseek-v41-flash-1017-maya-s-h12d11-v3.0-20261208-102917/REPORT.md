======================================================================
  LLM BENCHMARK REPORT
======================================================================

──────────────────────────────────────────────────────────────────────
RUN INFO
──────────────────────────────────────────────────────────────────────
  Run name:  deepseek-v41-flash-1017-maya-s-h12d11
  Model:     deepseek-v4.1-flash
  Hardware:  2x NVIDIA CMP 170HX 64GB (H12D-11, EPYC 7352, 125GB RAM)
  Backend:   Project Maya v1.2.8 (maya-ds4, Maya-S IQ2_XXS + DSpark drafter)
  Created:   2026-12-08T10:44:48
  Version:   3.0

──────────────────────────────────────────────────────────────────────
QUALITY & CORRECTNESS (compare_models.py)
──────────────────────────────────────────────────────────────────────
  Model: deepseek-v4.1-flash
  Quality: 22/22 (100.0%)
  Throughput (sequential): 60.9 t/s
  Avg TTFT (prefill): 6.666s
  Test                           Score      TTFT     Time
  ------------------------------------------------------------
  ZMQ Listener Bug               2/2 PASS  6.26s    122.2s
  PPLNS Mining Pool Bugs         3/3 PASS  7.48s    120.5s
  Payment System Bugs            4/4 PASS  6.56s    124.3s
  Stratum Protocol Bugs          5/5 PASS  8.71s    124.9s
  HiveOS Wrapper Creation        8/8 PASS  4.32s    92.9s

──────────────────────────────────────────────────────────────────────
DECODE RATE — PREFILL vs DECODE ISOLATED (decode_rate_bench.py)
──────────────────────────────────────────────────────────────────────
  Model: deepseek-v4.1-flash
  Tag: bench
  GPU: NVIDIA RTX A4000
  Median decode rate: 46.1 t/s
  Prefill scaling: 0.085s @ 500 tokens → 0.086s @ 6000 tokens
  Decode stable across context: Yes

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       0.085s    11.106s    44.9 t/s
  2000      0.089s    10.736s    46.5 t/s
  4000      0.088s    10.570s    47.2 t/s
  6000      0.086s    10.905s    45.8 t/s

──────────────────────────────────────────────────────────────────────
CONCURRENCY SCALING (parallel_benchmark.py)
──────────────────────────────────────────────────────────────────────
  Model: deepseek-v4.1-flash
  Sequential: 49.7 t/s (TTFT: 0.000s)

  Conc   Throughput   Per-Req    TTFT       p95 Lat
  -------------------------------------------------------
  1      49.4         49.4       0.046s     0.4s
  2      47.4         23.7       0.484s     2.8s
  4      50.8         12.7       9.934s     27.8s
  8      53.6         6.7        20.413s    47.8s ← peak

  Peak: 53.6 t/s @ concurrency=8 (1.1x speedup)

──────────────────────────────────────────────────────────────────────
KEY METRICS SUMMARY
──────────────────────────────────────────────────────────────────────
  Quality Score                       22/22 (100%)
  Avg TTFT (quality tests)            6.666s
  Decode Rate (isolated)              46.1 t/s
  TTFT @ min context                  0.085s
  TTFT @ max context                  0.086s
  Sequential Throughput               49.7 t/s
  Peak Concurrent                     53.6 t/s @ C=8
  Speedup                             1.1x

======================================================================

  Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.

──────────────────────────────────────────────────────────────────────
CONTEXT / LONG-CONTEXT LEG (32K)
──────────────────────────────────────────────────────────────────────
  Overall: PASS
  - needle_in_haystack: PASS (needle "GAMZIUN4" recovered verbatim)
  - multi_file_understanding: PASS (6/6 concepts: handle_submit, validate_share,
    submit_block, process_block, pplns, payout — correct share-to-payout trace)
