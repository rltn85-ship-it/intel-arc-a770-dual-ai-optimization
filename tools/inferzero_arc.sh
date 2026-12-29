#!/usr/bin/env bash
# Usage: bash tools/inferzero_arc.sh /path/to/inferzero /path/to/model.gguf [r3|r4|r5|m37|m38|m40]
# Run on two idle GPUs. Does not manage system services.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then echo "expected source directory, model path and optional preset" >&2; exit 2; fi
model=$(realpath -- "$2")
test -f "$model" && test -r "$model" || exit 2
cd -- "$1"
test -x bin/serverz
unset ARC_LOGITS_FULL ARC_W8_RESIDENT ARC_COPY_NGRAM ARC_COPY_MIN ARC_QSA_RT ARC_QSA_SLM ARC_TP_SIM IZ_LONG_CSV ARC_LAUNCH_STATS ARC_COPY_DRAFT ARC_PP_PIPE_FAULT_TEST
unset ARC_MOE_ONE ARC_MOE_RG_XMX ARC_MOE_TM ARC_MOE_GEMM_MIN ARC_BATCH ARC_WIDE_ROWS ARC_ATTN_PLAN ARC_QSA_SCAN ARC_GEMM_PLAN
unset IZ32_PAIR IZ32_Q IZ32_DN IZ32_TRACE ARC_GDN_SPEC_FUSE
unset ARC_MTP_AUTO ARC_XHOST ARC_MOE_GR_GU ARC_MOE_GR_DN ARC_GEMV_ROWS ARC_GV_SGNPOP
export ARC_PP_PIPE=1 ARC_NEMO_PP_TIER=1 ARC_XBUF=1
export IZ_NEMO_IQ_GEMM=1 ARC_MOE_Q2_GEMM=1 ARC_MOE_Q2_DOWN=2
export IZ_NEMO_QUERY=3 IZ_NEMO_STREAM=1
export ARC_XTIER_COMP=0 ARC_XRAM_GB=25
export ARC_COPY_DRAFT=1 IZ_NEMO_COPY=3 IZ_NEMO_TRIM=1 IZ_NEMO_VROW=1
case "${3:-r4}" in
  r3) ;;
  r4) export ARC_XHOST=1 ARC_MOE_GR_GU=4 ARC_MOE_GR_DN=2 ARC_GEMV_ROWS=1 ARC_GV_SGNPOP=1 ;;
  r5|m37|m38|m40)
    grep -q 'IZ32_PAIR' zero/engine_streams.h || { echo "Missing pair-r5.patch" >&2; exit 2; }
    export ARC_XHOST=1 ARC_MOE_GR_GU=4 ARC_MOE_GR_DN=2 ARC_GEMV_ROWS=1 ARC_GV_SGNPOP=1
    export IZ32_PAIR=1 IZ_NEMO_COPY=2 ARC_GDN_SPEC_FUSE=0
    if [[ "$3" != r5 ]]; then
      grep -q 'IZ37_COMPACT' zero/engine_compact.h || { echo "Missing m37.patch" >&2; exit 2; }
      unset IZ37_TAIL IZ37_TIMING M35_HEAD M37_DUAL M37_ARGMAX M37_TEST_OFF
      unset IZ38_TRACE IZ38_READS IZ38_FIXTURES IZ38_END IZ38_KV
      unset IZ40_SELECT IZ40_GU IZ40_Q IZ40_E IZ40_TEST
      export IZ_NEMO_COPY=7 IZ37_COMPACT=2 IZ37_PIPE_TAIL=96
      if [[ "$3" == m38 || "$3" == m40 ]]; then
        test -s zero/kernels/attn_sparse38.cl && grep -q 'IZ38_KV' zero/xe2/engine_xe2.h || { echo "Missing m38.patch" >&2; exit 2; }
        export IZ38_KV=1 IZ38_END=5
      fi
      if [[ "$3" == m40 ]]; then
        test -s zero/kernels/select40.cl && grep -q 'IZ40_SELECT' zero/xe2/engine_xe2.h || { echo "Missing m40.patch" >&2; exit 2; }
        export IZ40_SELECT=1
      fi
    fi
    ;;
  *) echo "expected r3, r4, r5, m37, m38 or m40" >&2; exit 2 ;;
esac
exec bin/serverz -m "$model" --alias local-mistral5-nano --host 127.0.0.1 --port 18172 \
  --gpus 2 --split layer --tensor-split 1,1 --ctx 65536 --chunk 2048 --mode precise \
  --slots 1 --no-webui --copy-draft --mtp-drafts 7
