# Dual Arc A770: Xe / Level Zero P2P and llama.cpp layer splitting
2026-12-07 — experimental report, not a production release.

## Environment
HP Z440, Xeon E5-2673 v4, DDR4 ECC RDIMM, two Arc A770 16 GB (Sparkle and Intel LE, PCI ID 8086:56a0), CPU-root PCIe 3.0 x16 links, 16 GB BARs. Ubuntu 26.04.1 LTS, custom Linux 7.3.7-mi50-p2p, xe on both devices, Secure Boot enabled. Power caps 180 W per GPU for the P2P inference trials. oneAPI 2026.2 icx/icpx, Release build, Level Zero loader libze_loader.so.1 (1.36.0 file). Exact installed compute-runtime version not established.

## Kernel
Added Intel Broadwell-EP host bridge 8086:6f00 to the PCI P2PDMA whitelist with REQ_SAME_HOST_BRIDGE; reference upstream commit e7b44579a6b4495c03720da49f2eeaf13a94ba69. CONFIG_PCI_P2PDMA=y. Xe already permits peer access. Built kernel and headers as Debian packages; signed boot image with local enrolled key (not distributed). Boot flags: i915.force_probe=!56a0 xe.force_probe=56a0 pci=realloc. Level Zero peer capability changed from false to true in both directions. This is hardware-specific, not a universal whitelist recommendation. Keep a known-good boot entry.

## Native benchmark
See direction.cpp and direction.csv. Compile with Level Zero SDK header and loader:
```sh
c++ -O2 -I/path/to/level-zero/include/level_zero direction.cpp -o direction -l:libze_loader.so.1
./direction > direction.csv
```
Two devices, both copy-capable queue groups, six sizes, nine repetitions, first two discarded, median of seven. Uniform-pattern readback passed 48/48. Group 0 (compute+copy) results:

| Queue device | Size | Pull us | Push us |
|---|---:|---:|---:|
| 0 | 4 KiB | 46.431 | 7.079 |
| 1 | 4 KiB | 34.874 | 6.624 |
| 0 | 1 MiB | 12435.113 | 111.542 |
| 1 | 1 MiB | 5733.035 | 111.163 |
| 0 | 64 MiB | 762487.704 | 6991.742 |
| 1 | 64 MiB | 484413.879 | 6673.922 |

64 MiB Push: 9.60–10.05 GB/s vs Pull 0.088–0.139 GB/s. Prior sequential pinned-host staging ~5 GB/s. Queue ownership matters; the exact hardware cause of slow reads is not proven. Group flags do not establish which physical engine executes the transfer.

## llama.cpp
Original local checkout HEAD fb8774a79f7138415cb6d48d5fc85c632bfcdc0f; experimental source is a copied tree without git metadata and includes earlier lab changes. Patch is a snapshot diff against the local original checkout, not verified against a clean upstream checkout. Model Qwen4-35B-A3B UD-Q4_K_XL, two GGUF shards 36.239 GB total, 33.75 GiB. No weights distributed.

Build options: GGML_SYCL=ON, GGML_SYCL_DNN=ON, GGML_SYCL_F16=OFF, GGML_SYCL_GRAPH=ON, GGML_SYCL_HOST_MEM_FALLBACK=ON, GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON, GGML_SYCL_SUPPORT_XMX=ON, GGML_BACKEND_DL=OFF. CMAKE_BUILD_TYPE=Release. Source oneAPI environment first. In the archived patch set LEVEL_ZERO_SDK_INCLUDE to the SDK include directory with level_zero/ze_api.h (e.g. pass -DLEVEL_ZERO_SDK_INCLUDE=/path/to/include to CMake). Loader path is Debian/Ubuntu x86-64 specific; adjust for other systems. The first two builds silently omitted the Level Zero compile definition because pkg-config did not find the SDK. Explicit include/link/definition fixed this; verify strings libggml-sycl.so contains PUSH_OK and inspect actual loaded library.

Runtime: ONEAPI_DEVICE_SELECTOR=level_zero:gpu, SYCL_CACHE_PERSISTENT=0 (avoids observed persistent cache crash), GGML_SYCL_ENABLE_GRAPH=1 for layer, GGML_SYCL_FORCE_SHARED_CONTEXT=1, GGML_SYCL_P2P_PUSH=1 for Push. Source queue owns synchronous immediate command list, wait both SYCL queues before copy, host fallback on failure. Experimental v4 GGML_SYCL_PUSH_REUSE=1 caches lists per thread/context/device; lifetime cleanup not yet implemented, not production-ready.

Example flags: --device SYCL0,SYCL1 --split-mode layer --tensor-split 1,1 --n-gpu-layers all --ctx-size 8192 --parallel 1 --threads 12 --threads-batch 16 --batch-size 512 --ubatch-size 512 --fit off --flash-attn off --cache-type-k f16 --cache-type-v f16 --override-tensor per_layer_token_embd=CPU --spec-type none --jinja --no-mmproj --reasoning off.

## Inference results
Tokens/s, same experimental harness; not independent statistical confidence intervals.

| Trial | Decode | Long | Prefill | Checks |
|---|---:|---:|---:|---:|
| v3 tensor control | 10.05 | 9.94 | 129.04 | 9/9 |
| v3 tensor Push | 11.27 | 11.17 | 131.82 | 5/6 failed suite |
| v3 layer control | 31.03 | 32.36 | 210.12 | 9/9 |
| v3 layer Push | 34.80 | 34.46 | 230.14 | 9/9 |

Layer Push +12.1% decode and +9.5% prefill vs same-build control. At least 2048 successful native API copy calls and 163,512,320 bytes logged for layer; tensor at least 88064 calls and 1.65 GB. These are API success counters, not physical bus tracing. Tensor failed one check and is not being pursued. Earlier layer baseline reached ~35 t/s, so improvement over the best historical baseline is not established. Prior v1/v2 comparisons did not actually compile native Push; do not interpret them as negative P2P results. v3 initial run aborted due to Python Path import error; rerun fixed harness without rebuilding engine.

## Current work
v4 layer-only matrix: control, Push, reusable lists, 45:55 split, 32K allocated context, MMID scheduling, repeat Push. Running at publication time; results pending. No production engine changes. Context allocation is not a full-length context validation. Need repeated measurements, stronger data-integrity patterns, command-list lifecycle cleanup, and actual agent integration tests before recommending deployment.
