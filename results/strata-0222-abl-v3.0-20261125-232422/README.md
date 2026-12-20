# Strata 0.2.22 battery — V100 SXM2 32GB + EPYC 7532

Model: SC117 abliterated Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS (original 0.1.45-era pack, NO repack).
Engine: Strata 0.2.22 (git b28ca95e3, source build, --cuda 12 / sm_70), upgraded from 0.1.45 same day.
Serving: 128K ctx, MTP --spec 4 --spec-min-p 0.70, kv int8 + kv-resident 32768, STRATA_ROUTE_TAIL_SKIP=0, vision on.
Driver 580.178.04. API via localhost forwarder :8400 (auth injection).

## Legs
- Quality: 22/22 (5/5 tests PASS) — up from 21/22 (95.5%) on 0.1.40/0.1.45-era runs.
- Context 131072: overall PASS (needle exact, multi-file concepts 6/6).
- Parallel: sequential 77.0 tok/s; c32 aggregate 90.7 tok/s (0.1.45-era peak: ~65) — +40%.
- Decode leg (v2.1): known Strata stream_buffered artifact (decode_sec meaningless, TTFT = whole response). Honest decode from server-side timings (same-day abl-vs-abl probes):
  - 12K prefill: 1,368 -> ~1,580 tok/s (+15%)
  - decode @ 12K depth: 85.5 -> 93.5 tok/s median (+9%)
  - short-chat: 72.9 -> 84.8 tok/s (+16%)

## Provenance
Baseline (0.1.45) + post (0.2.22) probe JSONs: agent box /home/user/projects/strata-0222-upgrade/.
Greedy near-tie single-token flips run-to-run are upstream-documented 0.2.x behavior (spec-decode verification), quality-neutral.
