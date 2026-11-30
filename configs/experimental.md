# Experimental configuration
Reference throughput profile (not a production recommendation). Supply your own compatible pack, GGUF shards, expert profile and MTP model paths.

```text
--max-context 8192 --kv int8 --vram-reserve-mib 3072
--prompt-cache 0 --expert-cache auto --prefill 256
--ple-io mmap --short-read 8192 --stream-experts --pcie-frac 0.16
--layer-split 27 --split-device 1 --trim-stage-weights
--spec 4 --pipeline-windows 0 --spec-min-p 0.5 --no-spec-split --pool-workers 19
```

```sh
ONEAPI_DEVICE_SELECTOR='level_zero:*'
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
SYCL_CACHE_PERSISTENT=0
UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
STRATA_MIRROR_MIB=49152
STRATA_VERIFY_STEPPED=0
STRATA_WINDOW_SYNC=1
STRATA_VERIFY_NO_HOST=0
STRATA_PF_XMX=2
STRATA_SYCL_GEMM_STAGE=1
STRATA_PREFILL_SYNC=1
STRATA_PF_STEP_SYNC=1
STRATA_DOORBELL_CHECK=1
STRATA_PER_DEVICE_VRAM=1
```

Cache experiment: enable --prompt-cache 3 --prompt-cache-root 512 --prompt-cache-every 0. Long-context experiment: --max-context 65536 --short-read 65536 --vram-reserve-mib 6144. These are experiment-specific overrides, not a fully validated combined configuration. Native IQ requires spec >=2. Exact upstream revision and full source patch are not included in this initial report.

Benchmark cold and warm requests separately; record prompt/completion/cached tokens, elapsed wall time and output correctness. For numeric tests allow sufficient completion budget and require an exact sequence without explanatory text. Keep production engine isolated.
