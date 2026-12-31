# Dual Intel Arc A770 AI Optimization

Experimental Strata and Hermes inference optimization on two Intel Arc A770 16 GB GPUs.

## December 31 update

[DBlaze verification on dual A770s](docs/M80-dblaze.md) · [43 measured requests](benchmarks/M80-dblaze.csv) · [test launcher](tools/inferzero_arc_m80.sh) · [patch series](docs/M80-dblaze.md#reproduce-the-experiment)

For one 63,508-token coding task, the 256-thread verification path raised median decode from 53.11 to 60.10 tok/s with prefix reuse. With a fresh prompt, decode rose from 47.46 to 53.85 tok/s while time to the first visible character increased by 0.13 seconds. The candidate changed the generated import. This experiment left the automatic routing profile in service.

## December 30 update

[InferZero tensor parallelism with fast compute and FP16 KV](docs/2026-12-30-inferzero-tp-hybrid.md) · [paired timings](benchmarks/2026-12-30-inferzero-tp-hybrid.csv) · [cumulative patch](patches/inferzero-arc/m66-tp-hybrid.patch) · [launch profiles](tools/inferzero_arc_tp_hybrid.sh)

With the same IQ2_XXS model on two A770 cards, the hybrid profile raised decode from 40.62 to 46.63 tok/s on a 63,508-token request. The first visible answer arrived at 71.64 s instead of 98.01 s. The report includes a structured-answer regression and the build steps.

## December 29 update

[InferZero M37–M40 for NemoChonk Nano on two A770s](docs/2026-12-29-inferzero-m40.md) · [timings](benchmarks/2026-12-29-inferzero-m40.csv) · [GPU kernel breakdown](benchmarks/2026-12-29-inferzero-m40-phases.csv)

On a 63,508-token code task, prefill rose from 682.48 to 1,017.65 tok/s and decode from 34.99 to 40.60 tok/s. Short chat stayed near 53 tok/s. The report separates the sparse attention and key selection changes and includes the patch order and launch presets.

[DeepSeek V4.1 Flash 1214 on two A770s](docs/2026-12-29-deepseek-dspark.md) · [paired measurements](benchmarks/2026-12-29-deepseek-dspark.csv) · [request settings](configs/2026-12-29-deepseek-dspark.py)

With the same expert placement, DSpark raised aggregate decode from 19.43 to 23.96 tokens/s on three inventory prompts (2,244–8,511 uncached tokens). The test used tensor parallelism in both runs.

## Results (2026-11-30)
| Benchmark | Baseline | Tuned |
|---|---:|---:|
| Prose throughput | 11.14 t/s | 19.34 t/s |
| Code throughput | 14.00 t/s | 24.27 t/s |
| Repeated prompt | 71.59 s | 0.93 s |
| Hermes file task | 220.87 s | 9.83 s |

64,965-token input marker retrieval passed in 2,243.897 seconds. Cold and warm cache measurements are distinct. Throughput is end-to-end, not pure decode. Production deployment is unchanged.

## Environment
HP Z440, Xeon E5-2673 v4, Ubuntu 22.04.5, Linux 6.18.56, dual Arc A770 16 GB, oneAPI 2026.1. Qwen3.8 Flash Next IQ2_XS.

## December 26 update

The [dual-A770 source-queue P2P report](docs/2026-12-26-nemochonk-p2p.md) covers the 62K layer-split benchmark, post-P2P profiling, and the opt-in SYCL copy patch.

## December 27 update

- [NemoChonk on two A770s, SYCL vs InferZero](docs/2026-12-27-inferzero.md) · [timings and output hashes](benchmarks/2026-12-27-inferzero.json) · [fixed-length replay tool](tools/nemochonk_replay.py)
- [InferZero round 5, 24-question chat benchmark](docs/2026-12-27-inferzero-chat24.md) · [results](benchmarks/2026-12-27-inferzero-chat24.json) · [replay](tools/arc_chat24.py)
- [InferZero rounds 1–4, patches and chat results](docs/2026-12-27-inferzero-tuning.md) · [metrics](benchmarks/2026-12-27-inferzero-tuning.json)
- [Incremental SYCL kernel changes and A/B results](docs/2026-12-27-sycl-abc.md)

These runs used a P620 with a 65,536-token context and 2,048-token prefill chunks. The older Strata results above use a different platform and model.

## Documentation
- [한국어 기술 보고서](docs/report-ko.md)
- [Benchmark CSV](benchmarks/results.csv)
- [Experimental configuration](configs/experimental.md)

## Open issues
Batch GEMM Level Zero invalid argument; pipeline synchronization overrun; MTP output corruption and numeric output budget; Vulkan device initialization failure. The initial results above describe a layer-split setup. The December 30 update documents a separate tensor-parallel build and measurements.
