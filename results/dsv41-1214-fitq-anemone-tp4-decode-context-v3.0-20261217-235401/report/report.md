# LLM BENCHMARK REPORT


## Run Info

- **Run name**: dsv41-1214-fitq-anemone-tp4-decode-context
- **Model**: DeepSeek-V4.1-Flash-1214
- **Hardware**: 4x NVIDIA CMP 170HX 64GB (EPYC 7532, PCIe Gen2 x16)
- **Backend**: Anemone v0.0.14-beta TP4_FITQ (CUDA 13.3/GCC 13.3 native build, 3.0bpw fitq-hybrid map)
- **Created**: 2026-12-17T23:54:56
- **Bench version**: 3.0

## Decode Rate (Prefill vs Decode Isolated)

*Source: results/dsv41-1214-fitq-anemone-tp4-decode-context-v3.0-20261217-235401/decode/decode_rate_DeepSeek-V4.1-Flash-1214_20261217_235401.json*

```
  Model: DeepSeek-V4.1-Flash-1214
  Tag: bench
  GPU: NVIDIA RTX A4000
  Median decode rate: 83858.5 t/s
  Prefill scaling: 2.941s @ 500 tokens → 3.496s @ 6000 tokens
  Decode stable across context: Yes

  Context   TTFT       Decode     Rate
  ---------------------------------------------
  500       2.941s    0.006s    82624.4 t/s
  2000      3.208s    0.006s    83678.1 t/s
  4000      3.206s    0.006s    84652.9 t/s
  6000      3.496s    0.006s    84478.6 t/s
```

## Key Metrics Summary

| Metric | Value |
|--------|-------|
| Decode Rate (isolated) | 83858.5 t/s |
| TTFT @ min context | 2.941s |
| TTFT @ max context | 3.496s |

---

*Note: throughput numbers from bench versions before v2.0 counted prompt+completion tokens and should not be compared to v2+ completion-only decode rates. See REFACTORING.md for details.*
