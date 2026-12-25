# Dual Arc A770 source-queue P2P and 62K prefill

## Setup

Two Arc A770 16 GB GPUs, Linux `xe`, oneAPI 2026.2, and a SYCL build derived from llama.cpp revision `237d04487aef89b40e1b564bda5843308ac71b48`. The model was NemoChonk Nano 95B-A7B Preview GSQ-RCO-IQ2_XXS. Both runs used layer splitting, one slot, a 65,536-token context, batch size 4,096, microbatch size 2,048, no MTP, and a 63,488-token synthetic input followed by 96 greedy tokens. Warm-up requests preceded the timed run. Prompt-cache reuse was disabled for the timed request.

## Measured results

| Metric | Destination queue | Source queue |
|---|---:|---:|
| Client time to first token (s) | 113.819 | 96.633 |
| Prefill (tok/s) | 558.14 | 657.48 |
| Decode (tok/s) | 27.95 | 27.97 |
| Full response (s) | 117.222 | 100.033 |
| 72 MiB copy, median of 30 (ms) | 555.565 | 3.833 |
| 72 MiB copy, total of 30 (s) | 16.666 | 0.115 |

All 96 token IDs and the decoded text matched. A local function call and tool-result round trip passed in both runs. This is one matched 62K comparison on the tested system.

## Source-queue copy

The [patch](../patches/2026-12-26-sycl-source-queue-p2p.patch) adds an opt-in source-queue path in the synchronous cross-device copy. It checks the source GPU's access to the destination, uses the source SYCL queue, waits before returning, and falls back to the existing copy path on failure. The buffer-copy caller drains the producer and consumer queues before entering this path. The benchmark measured the copy call after that synchronization.

Apply the patch to the specified revision and build the SYCL backend using the usual llama.cpp build configuration. Set `NEMO_P2P_PUSH=1` for the test and `NEMO_P2P_TIMING=1` to log source, destination, byte count, and duration. Compare with `NEMO_P2P_PUSH` absent. Check for `NEMO_P2P push-sycl` in the diagnostic log and compare generated token IDs. The tested runtime also included separate local inference optimizations, so this patch alone does not reproduce the full configuration.

## Profile after P2P

A separate instrumented run sampled two 2,048-token microbatches near each listed prompt position. Percentages are shares of measured scheduler work in those samples. Instrumentation serializes some work, so these percentages describe the samples rather than the full request's uninstrumented wall time.

| Operation | Near 4K | Near 32K | Near 56K |
|---|---:|---:|---:|
| Attention | 4.98% | 16.78% | 24.71% |
| Routed expert up projection | 17.92% | 14.55% | 12.66% |
| Routed expert down projection | 19.29% | 15.80% | 13.77% |
| Indexer scoring and Top-K | 1.22% | 4.46% | 6.93% |
| GPU-to-GPU copy | 0.15% | 0.12% | 0.11% |

In the late sample, the down-projection kernel took roughly 12.50 ms per measured layer call at the median, versus 1.59 ms for activation packing and 0.14 ms for scheduling. The fused kernel includes weight decode and DPAS. These figures alone do not separate those two costs.

The same engine rejected NemoChonk tensor split mode at model load, so all inference numbers here are from layer splitting.

## IQ2_XXS down-projection split and sign-fold experiment

The late-prompt device-clock sample covered 28 IQ2_XXS down-projection launches, with one work item measured per launch. Shares of its instrumented K-loop time were **11.11%** for compressed-weight reads and scale setup, **27.30%** for dequantization, **25.91%** for DPAS tile preparation and accumulation, and **35.68%** for the remaining work and measurement overhead. These are samples from one quantization format. They are neither GPU-wide utilization nor isolated hardware throughput.

The [experimental sign-fold patch](../patches/2026-12-26-experimental-iq-sign-fold.patch) computes four sign-byte parity bits together instead of processing each byte separately. It retains the same grid values, scales, FP16 conversion, and XMX accumulation order. Activation packing was unchanged. A CPU check covered all 128 values in each byte position and 10,000 deterministic packed inputs.

| Warmed 62K run | P2P control | P2P plus sign fold |
|---|---:|---:|
| First token (s) | 96.69 | 96.80 |
| Prefill (tok/s) | 657.09 | 656.36 |
| Decode (tok/s) | 28.06 | 28.09 |
| Full response (s) | 100.079 | 100.183 |

Both reruns used the same settings with the SYCL persistent compilation cache disabled. All 96 output token IDs and text matched, and both tool-call checks passed. The sign-fold variant yielded no measured end-to-end improvement. The deployed configuration retains the source-queue P2P path without the experimental sign fold.
