# V100 + Strata: Qwen3.8-Flash-Next IQ2_XS @ 128K ctx (full battery v3.0)

**Date**: 2026-10-02 | **Run**: `v100-qwen38-flashnext-iq2xs-strata-128k-v3.0-20261002-123655`
**Hardware**: 1x Tesla V100 SXM2 32GB (sm_70, Volta) + AMD EPYC 7532 (32c/64t) + 125GB RAM
**Software**: Strata engine 0.1.35, experimental `STRATA_EXPERIMENTAL_SM60=1` build (compiled on-box, CUDA 12.8, driver 580.178.04 via HiveOS nvidia-driver-update)
**Model**: Qwen3.8-Flash-Next (125B/6B-active MoE, 24,576 experts) — GSQ-RCO IQ2_XS, 131072 ctx, vision off

First published Strata/Volta results (community benchmarks had none for sm_70; sm_70 is admitted only via Strata's experimental flag).

## Quality: 21/22 (95.5%)

| Test | Score | TTFT | Time |
|---|---|---|---|
| ZMQ Listener Bug (easy) | 2/2 | 73.3s | 73.3s |
| PPLNS Mining Pool Bugs (hard) | 3/3 | 88.9s | 89.0s |
| Payment System Bugs (expert) | 4/4 | 94.6s | 94.6s |
| Stratum Protocol Bugs (nightmare) | **5/5** | 59.7s | 59.7s |
| HiveOS Wrapper Creation (practical) | 7/8 (missed: correct directory structure) | 59.0s | 59.0s |

Sequential harness throughput 95.3 tok/s (thinking budgets up to 6K tokens). Ties the 95.5% tier (GLM-4.5-Air, QwQ-32B, Qwen3-32B, Magistral) from the 8xA4000 table; Stratum nightmare 5/5 matches Devstral-2-123B/Nemotron/Qwen3-Coder.

## Parallel (single-stream engine)

| Conc | Aggregate t/s | Avg latency |
|---|---|---|
| 1 | 37.0 | 0.9s |
| 2 | 53.8 | 1.7s |
| 4 | 59.2 | 10.0s |
| 8 | 62.2 | 16.6s |
| 16 | 63.1 | 41.8s |
| 32 | **65.2** | 81.4s |

Strata serves one concurrent stream; queued requests serialize. Aggregate saturates ~65 tok/s (1.1x over sequential) while latency grows linearly — not a continuous-batching engine. Optimal concurrency per auto-detect: 4.

## Long context: 100,000 tokens — PASS (all 3)

- Needle-in-haystack: exact at mid-depth (needle_position 201,865 chars)
- Multi-file understanding: 6/6 concepts, full share-submission flow reconstructed
- Cross-reference: 4/4 (n_multiplier, min_payout, byte_order, port)

## Decode leg — MEASUREMENT ARTIFACT, use these numbers instead

The v2.0 decode leg computes decode = last-byte minus first-byte. Strata buffers streams (`stream_buffered: true`; whole response flushed at completion), so the leg timed a TCP flush: "131,543 tok/s" is not a real rate. Real generation (server-side timings + cold first-runs):

- **Decode: ~65 tok/s** at 500-token completions (7.6-7.8s total per run), 52-61 tok/s at depth, 76 tok/s warm short-chat, draft-accept ~73% (51/70)
- **Prefill: ~900-1,050 tok/s cold** from 0.5K to 6K prompts (bench medians were warm-cache repeats); 1,015 tok/s measured at 12K; ~100K prompt = ~100s
- GPU: 25.7-25.9 GiB VRAM hot-expert cache (19,118-19,243 experts), ~100W under load

## Config + restore

- `~/Strata/run-iq2_xs.sh` (config: `~/Strata/strata-iq2_xs.json`, IQ2_XS @ 131072 ctx, key in config)
- RAM use ~40 GiB of 125; KV streams from RAM. IQ3_XXS/IQ3_S fit (47/54.8 GB req) if quality matters more than speed.
- Displaced the previous V100 workload (vLLM-tq Qwen3.6-35B, 49.4 t/s @14K): `bash /mnt/kioxia/relaunch-qwen36-configB.sh` restores it (live args were 65536 ctx / max-num-seqs 2, saved in `/mnt/kioxia/qwen36-LIVE-args-20261002.txt`).

## 0.1.40 re-measure (2026-10-03, official --cuda 12 engine)

Repo updated d9ab843 (0.1.35) → 82f46a8 (v0.1.40.1); engine rebuilt via the now-official CUDA-12 path (no env flag), same config (IQ2_XS, 131072 ctx, vision gpu). New upstream V100 work applies: #540 leaner attention, #600 mma.m8n8k4 prompt attention, #655 BF16 projections on FP16 tensor cores, plus `--kv-resident 32768` (KV in VRAM to 32K). The quality battery above was run at 0.1.35 and is unaffected; the speed rows move:

| Metric | 0.1.35 (this battery) | 0.1.40 re-measure |
|---|---|---|
| 12K prefill | 1,015 tok/s | **1,417 tok/s** (+40%) |
| Decode @ 12K depth | 52-61 tok/s | **84.2 tok/s** |
| Warm short-chat decode | 76.2 tok/s | 76.1 tok/s (HBM-bound, unchanged) |
| Correctness (12K codeword) | PASS | PASS |
| Vision | works | re-verified |

Server-side `timings` methodology as before. Upstream's OLDER_GPUS.md now carries a Volta/V100 support-matrix row with reporter numbers (prefill 1,123-1,251 tok/s on UD-IQ4_XS, +22% IQ2_XS prompt from #540) — this run's 1,417 tok/s at 12K is consistent with those once kv-resident is accounted for.
