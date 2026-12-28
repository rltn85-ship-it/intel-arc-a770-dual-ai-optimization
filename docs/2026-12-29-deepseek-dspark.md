# DeepSeek V4.1 Flash 1214 on two Arc A770s

**한국어 요약** — 전문가 재배치 후 같은 조건에서 DSpark를 추가했다. 재고 질문 3개의 디코딩은 19.43에서 23.96 tok/s로 올랐다. 짧은 질문은 드래프트를 건너뛴다. 일반 대화와 62K 입력에서 같은 향상을 보장하지 않는다.

## Setup

P620, dual A770 16 GiB, custom InferZero, GSQ-RCO IQ1_S, tensor parallelism, one slot, 65,536-token capacity, 512-token chunks, 45 GiB expert RAM setting. Separate 1214 DSpark MXFP4 file with three proposals. DSpark uses the model's MTP modules. The target verifies proposals.

[Request generator and selected environment values](../configs/2026-12-29-deepseek-dspark.py) · [Per-request CSV](../benchmarks/2026-12-29-deepseek-dspark.csv)

The Python example prints JSON requests locally. These flags depend on local engine changes. This report does not distribute the engine, weights, hot lists or machine-specific service configuration. The 64K setting describes capacity. The new combination was tested up to 8,511 uncached input tokens.

## Expert placement before adding DSpark

Two passes per configuration. Each measured pass excluded warmup and covered seven prompts, 4,801 input tokens and 475 output tokens. Rates use total tokens divided by total phase time. Hits weight each prefill expert by its routed token count.

| Placement | Slots across cards | Prefill hit rate | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| Baseline | 3,046 | 51.81% | 280.12 | 19.73 |
| Extra slots | 3,099 | 52.80% | 281.61 | 19.91 |
| Extra slots and reranking | 3,099 | 54.58% | 304.84 | 20.36 |

Reduced the driver reserve from 512 to 320 MiB per card. Ranked experts from five separate training prompts using question coverage and capped frequency. Replaced 289 entries and filled 53 additional slots. All 14 responses and finish reasons matched the baseline. The fastest shared-expert split tested reached 19.84 tok/s with 4/7 exact matches, so we retained the single-owner configuration.

Instrumented decode barrier time changed from 3.58 to 3.68 ms/token on rank 0 and from 9.24 to 8.76 on rank 1. These waits overlap work on the other card. Instrumentation adds overhead. Adding the waits would overstate the cost.

## Paired DSpark test

Kept the same ranking, seed 1214 and greedy decoding. The draft used about 0.696 GiB per card, reducing target expert slots to 1,375 and 1,525. The engine bypassed drafting below 2,048 prompt tokens.

| Inputs | Prefill off → configured | Decode off → configured |
|---|---:|---:|
| Three short requests | 67.97 → 67.30 | 19.81 → 20.06 |
| Three inventory requests | 312.41 → 318.80 | 19.43 → 23.96 |

The longer requests accepted 156 of 178 proposals (87.6%). Decode improved 23.3%. All six texts matched, including two short responses that reached the generation limit. Exact text agreement does not establish general accuracy. Each prompt ran once per configuration. Repetitive inputs can favor speculative decoding. The 30 tok/s goal remains open.

## Agent integration and cleanup

- The model picker launches a dedicated user service. The benchmark dashboard checks the process owner, executable, model path, loopback binding and alias before using the endpoint.
- Hermes and OpenCode share one slot. A dedicated route sets temperature zero because sampled requests skipped drafting. Both agents completed arithmetic and read a temporary file containing a random value. Hermes accepted 51/51 proposals during one tool call. OpenCode used the short bypass and a separate 3,228-token request confirmed MTP activation.
- The previous cleanup excluded managed model services and required a live llama-swap endpoint. Both VRAM and RAM dialogs now offer a model-only preview. The server checks allowed model unit names, ownership, cgroup, PID and start time again before stopping a service. The preview still works when llama-swap is offline.
- Live previews identified DeepSeek. Stop tests used a disposable user service with unrelated targets and the cache drop excluded. Production DeepSeek remained online. No physical RAM release measurement was made.
