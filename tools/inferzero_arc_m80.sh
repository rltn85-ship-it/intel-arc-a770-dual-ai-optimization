#!/usr/bin/env bash
# Loopback only. Caller owns the test directory and both GPUs.
set -euo pipefail
umask 077
ulimit -c 0

if (( $# != 5 )); then
    echo "Usage: bash $0 ENGINE MODEL.gguf DRAFT.gguf KO.bin MASK_FILE" >&2
    exit 2
fi
engine=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
draft=$(realpath -e -- "$3")
ko=$(realpath -e -- "$4")
mask_file=$(realpath -e -- "$5")
port=${INFERZERO_TEST_PORT:-18179}
test -x "$engine/bin/serverz"
for f in "$model" "$draft" "$ko" "$mask_file"; do
    test -f "$f"
    test -r "$f"
done
test "$(wc -c < "$ko")" -eq 262144
case "$(cat -- "$mask_file")" in
    0|1|2|4|8|9|13|24) ;;
    *) echo "Unmeasured or invalid M80 mask" >&2; exit 2 ;;
esac
cd "$engine"

unset ARC_LOGITS_FULL ARC_W8_RESIDENT ARC_COPY_NGRAM ARC_COPY_MIN ARC_QSA_RT ARC_QSA_SLM ARC_TP_SIM IZ_LONG_CSV ARC_LAUNCH_STATS ARC_COPY_DRAFT ARC_PP_PIPE_FAULT_TEST
export ARC_PP_PIPE=1 ARC_NEMO_PP_TIER=1 ARC_XBUF=1
unset ARC_MOE_ONE ARC_MOE_RG_XMX ARC_MOE_TM ARC_MOE_GEMM_MIN ARC_BATCH ARC_WIDE_ROWS ARC_ATTN_PLAN ARC_QSA_SCAN ARC_GEMM_PLAN
export IZ_NEMO_IQ_GEMM=1 ARC_MOE_Q2_GEMM=1 ARC_MOE_Q2_DOWN=2
export IZ_NEMO_QUERY=3 IZ_NEMO_STREAM=1
export ARC_XTIER_COMP=0 ARC_XRAM_GB=25
unset IZ_NEMO_TRIM IZ_NEMO_COPY IZ_NEMO_VROW ARC_MTP_AUTO
export ARC_COPY_DRAFT=1 IZ_NEMO_COPY=3 IZ_NEMO_TRIM=1 IZ_NEMO_VROW=1
export ARC_XHOST=1 ARC_MOE_GR_GU=4 ARC_MOE_GR_DN=2 ARC_GEMV_ROWS=1 ARC_GV_SGNPOP=1 IZ32_PAIR=1 IZ_NEMO_COPY=2 ARC_GDN_SPEC_FUSE=0
unset IZ37_TAIL IZ37_TIMING M35_HEAD M37_DUAL M37_ARGMAX M37_TEST_OFF
export IZ_NEMO_COPY=7 IZ37_COMPACT=2 IZ37_PIPE_TAIL=96
unset IZ38_TRACE IZ38_READS IZ38_FIXTURES IZ38_END
export IZ38_KV=1 IZ38_END=5
unset IZ40_SELECT IZ40_GU IZ40_Q IZ40_E IZ40_TEST IZ32_Q IZ32_DN
export IZ40_SELECT=1
unset M45_ROUTE M45_TRACE M45_GRF ARC_MOE_CG ARC_MOE_WY ARC_MOE_XW8 ARC_MOE_XW8_TEST ARC_MOE_RG_TH
export ARC_MOE_CG=4 ARC_MOE_WY=1
unset M45_ROUTE M45_TRACE M45_GRF ARC_MOE_XW8 ARC_MOE_XW8_TEST ARC_MOE_RG_TH
unset IZ47_POLICY IZ51_TRACE IZ52_PLAN IZ52_MASK
export IZ47_POLICY=3
unset ARC_TP_SIM ARC_TP_HANG ARC_TP_P2P ARC_TP_RS_MIN ARC_TP_SH_SPLIT ARC_TP_RG_GU ARC_TP_STAGE_PRE
unset IZ37_SCOPE ARC_LAUNCH_STATS ARC_PROMPT_CKPT_GB ARC_MOE_G ARC_MOE_GR_DN_S ARC_MT_STACK
unset ARC_MOE_RL_GU ARC_MOE_RL_DN ARC_MOE_RL_GU_S ARC_MOE_RL_DN_S ARC_GEMV_ROWS ARC_GV_SGNPOP ARC_MOE_CG ARC_GDN_SPEC_FUSE
unset IZ52_QKV IZ53_SUM IZ54_GEMM IZ55_TRACE IZ55_END
export ARC_MOE_G=64
export ARC_MOE_GR_DN_S=1
export IZ38_END=5
export IZ38_KV=1
export IZ40_SELECT=1
export IZ47_POLICY=3
export IZ51_TRACE=1
export IZ52_MASK=63
export IZ52_PLAN=2
export IZ52_QKV=1
export IZ53_SUM=30
export IZ54_GEMM=1
export IZ55_END=1
export IZ55_TRACE=1
export ARC_GDN_SPEC_FUSE=0
export ARC_GEMV_ROWS=1
export ARC_GV_SGNPOP=1
export ARC_MOE_CG=4
unset IZ65_INT8_SELECT ARC_FN_KV16
export ARC_FN_KV16=1 ARC_TP_P2P=prompt
export IZ77_TP_COMPACT=2 IZ77_TP_MIN_BYTES=0
export IZ81_STAGE=1 IZ78_TP_PEER_FENCE=0 IZ79_PEER_EMIT=0
unset IZ80_PROBE ARC_COPY_DRAFT ARC_MTP_VOCAB IZ97_KO_MASK
export IZ97_KO_MASK="$ko" IZ98_OBSERVE=0 IZ98_RESET=0
export IZ99_WIDTH=5 IZ99_COPY=1 IZ99_GATE=2 IZ99_CUT=0.08 ARC_DFL_P=0.1 ARC_MTP_AUTO=0 IZ101_AUTO=1
export IZ102_LOCAL_AB="$mask_file"

exec bin/serverz -m "$model" --alias local-mistral5-nano --host 127.0.0.1 --port "$port" \
    --gpus 2 --split tensor --ctx 65536 --chunk 2048 --mode fast --slots 1 \
    --no-webui --dflash "$draft" --draft dflash --mtp-drafts 7
