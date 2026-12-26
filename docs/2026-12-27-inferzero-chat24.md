# InferZero round 5 on dual A770s

**Korean chat decode averaged 46.93 → 49.76 tok/s (+6.0%).** Total HTTP time per 24-question set changed from 242.39 to 228.97 seconds. The target of 60 tok/s across ordinary questions remains unmet. The combined preset was selected for the separate InferZero launcher. The existing SYCL service is independent.

[Round 4 baseline](2026-12-27-inferzero-tuning.md) · [Measurements by question](../benchmarks/2026-12-27-inferzero-chat24.json) · [Question set and scoring](../tools/arc_chat24.py)

## Method

Same P620, two 16 GiB Intel Arc A770 cards, 20+20 layer split, driver 26.44.40734.8, 65,536-token context, 2,048-token chunks, precise mode, one slot. NemoChonk Nano 95B-A7B Preview GSQ-RCO IQ2_XXS. Weights and quantization unchanged. The 24 synthetic Korean prompts contain 35–61 tokens each. Requests are single-turn and sequential, temperature 0, no reused prompt tokens, 1,536-token limit. The model maps a request to disable reasoning to low reasoning. A full match requires matching SHA-256 over reasoning, a NUL and the visible answer, plus matching generated token count. This is a consistency check against the previous engine settings. It does not measure factual accuracy.

| Run | Decode tok/s | HTTP s | Visible | Full | Accepted/proposed |
|---|---:|---:|---:|---:|---:|
| Baseline A1 | 46.74 | 243.37 | 24/24 | 24/24 | 0/0 |
| Broader proposals with split GDN verification | 49.17 | 231.64 | 24/24 | 24/24 | 951/1447 |
| Combined B1 | 49.77 | 228.94 | 24/24 | 24/24 | 949/1447 |
| Baseline A2 | 47.13 | 241.40 | 24/24 | 24/24 | 0/0 |
| Combined B2 | 49.75 | 229.01 | 24/24 | 24/24 | 949/1447 |
| Paired read only | 47.72 | 238.48 | 24/24 | 24/24 | 0/0 |
| Q/K/V packed IQ1 only | 47.12 | 241.43 | 24/24 | 24/24 | 0/0 |
| Expert down packed IQ1 only | 47.14 | 241.34 | 24/24 | 24/24 | 0/0 |

Generation rate per run is total completion tokens divided by total reported generation time. Wall times exclude engine startup. Paired A/B averages use A1, B1, A2, B2 in that order. Faster on 24 and 23 of 24 questions respectively. Each matched run produced 11,075 tokens. The per-run wins field in the JSON always compares against A1. The paired wins use each corresponding control. The initial three-question screen is listed separately in the JSON. Other single runs are diagnostics.

## Four experiments

1. **Draft verification.** Forcing mode 2 on the short Wi-Fi question changed 509 generated tokens to 674. The diagnostic build (separate from timed requests) traced the last row for each position, layer and checkpoint after speculative retries. The first observed mixer-output change was at zero-based position 88, layer 0, checkpoint 2, immediately after the mixer. Checkpoints 0 and 1 still matched. The input at position 89 changed. Disabling GDN verification fusion restored the reference result and all observed row digests for this prompt. This switch also changes how recurrence and convolution history are saved and replayed. The test cannot isolate one instruction. Timings from blocking readbacks are excluded. The combined preset uses IZ_NEMO_COPY=2 with ARC_GDN_SPEC_FUSE=0. The model still verifies the proposals. Mode 2 can find repeated text in the generated history as well as the input. The baseline mode 3 only searches the input and skips prompts shorter than 128 tokens.
2. **Q/K/V.** IZ32_Q=1 uses packed integer operations to unpack IQ1 grid bytes on eligible single-row projections. A second variant (IZ32_Q=2) specializes K=3072 and unrolls by two. The three-question screen found 47.09 and 46.53 tok/s respectively. Neither was selected.
3. **Expert down projection.** IZ32_DN=1 tests the same packed decoder on the single-token IQ1_M and IQ1_S expert path. The byte operation was checked for all 162 four-lane grid and delta combinations. No repeatable standalone benefit was established. Disabled.
4. **Stream reads.** IZ32_PAIR=1 uses two independent workgroups of one dispatch to read the original residual before attention writes. Only the attention group quantizes. The 129-step profile showed 101 → 73 stream-read launches per decoded token, summed over both stages. In a separate run with just paired reads, the two stages spent 151.29 → 115.02 ms in stream reads over 129 one-token steps (−24.0%). These are summed kernel times, separate from HTTP timing.

## Long replay

* 2K first — prefill 657.20 → 658.94 tok/s, decode 41.14 → 45.71 tok/s, 96/96 output tokens matched.
* 2K repeat — prefill 718.22 → 716.80 tok/s, decode 59.77 → 69.67 tok/s, 96/96 output tokens matched.
* 62K — prefill 710.76 → 703.83 tok/s, decode 65.47 → 66.37 tok/s, 256/256 output tokens matched.

The combined setting was selected for ordinary chat decoding. In the single 62K comparison, prefill fell by 0.98%. Total engine time rose from 93.22 to 94.05 seconds despite faster decoding. No long-input end-to-end gain is claimed. Fixed input replay has repeated text. Its draft acceptance rate and throughput should not be extrapolated to chat. Two pairs of short runs and a fixed replay cannot establish identical results for other prompts, sampling settings or drivers.

## Reproduce

Follow the [base build instructions](2026-12-27-inferzero-tuning.md) through applying r4.patch to the clean upstream commit. Before building, apply [pair-r5.patch](../patches/inferzero-arc/pair-r5.patch) and [iq-r5.patch](../patches/inferzero-arc/iq-r5.patch) once. The IQ experiments are off by default. For diagnostic tracing only, use [trace-r5.patch](../patches/inferzero-arc/trace-r5.patch) alone on top of r4.patch in a separate tree with IZ32_TRACE=1. Never use the trace build for timing.

```bash
git -C "$IZ" apply "$PWD/patches/inferzero-arc/pair-r5.patch"
git -C "$IZ" apply "$PWD/patches/inferzero-arc/iq-r5.patch"
(cd "$IZ" && bash build.sh serverz && bash build.sh runz)
bash tools/inferzero_arc.sh "$IZ" "$MODEL" r5
```

Start with r4 on the baseline build in a separate run, then r5. Use a second terminal after each server has loaded. Stop one server before starting the next.

```bash
# With r4 running
python3 tools/arc_chat24.py --write before.json
# With r5 running
python3 tools/arc_chat24.py --write after.json --reference before.json
# Offline
python3 tools/arc_chat24.py --read after.json --reference before.json
```

The public data contains numeric timings and match indicators. Generated answers, internal reasoning, weights, binaries, local paths and service configuration are excluded. Upstream [license](../patches/inferzero-arc/LICENSE) and [notice](../patches/inferzero-arc/NOTICE) apply to the accompanying InferZero patches.
