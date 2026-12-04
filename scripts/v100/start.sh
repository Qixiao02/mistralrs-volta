#!/usr/bin/env bash
# Starts the OpenAI compatible server on V100 GPUs. Every knob is an env var, see README.md.
#   ./start.sh            run in the foreground
#   ./start.sh --daemon   run detached, log in LOG_DIR/serve.log
# The model family is read from MODEL_DIR/config.json, and so is the vision tower (prepare-model.sh with VISION=1 keeps it).
# Swift-1.5-Qwen3.8-Flash-Next (tuned and validated), TOPOLOGY=auto|tp4|tp8|htp8:
#   tp4  (4 GPUs, default for 4 cards): I8G64 KV 163,840 tokens, MAX_SEQS=8, PREFIX_CACHE_N=12, chunk 20,480, MTP4 (or DFlash2 block8 with MTP_MODEL), shortest-remaining.
#   tp8  (8 GPUs, flat TP8 / NVSwitch): I8G64 KV 262,144 tokens, MAX_SEQS=8, PREFIX_CACHE_N=16, chunk 8,192, MTP4, adaptive.
#   htp8 (8 GPUs, dual-NV2-island default for 8 cards): I8G64 KV 262,144 tokens, MAX_SEQS=8, PREFIX_CACHE_N=16, chunk 12,288, MTP5+EMA (or DFlash2 block8 with MTP_MODEL), hybrid_ep2 + symmetric island AR.
#   PROFILE=speed: f16 KV cache (tp4: 614,400 tokens / 4 seqs / chunk 8,192; htp8: 262,144 tokens / 8 seqs / chunk 12,288); text only.
# Qwen4-35B-A3B (FP8 & NVFP4, tuned and validated), TOPOLOGY=auto|tp2|tp4|tp8|htp8:
#   tp2  (2 GPUs / 64GB): I8G64 KV 1M tokens, PLE_RESIDENT=0 + HC_W8=1, DFlash2 block8 with MTP_MODEL.
#   tp4  (4 GPUs): PROFILE=capacity (I8G64 KV 1M) or PROFILE=speed (native f16 KV 262K), PLE_RESIDENT=auto, DFlash2 block8.
#   htp8 (8 GPUs, dual-NV2-island default for 8 cards): hybrid_ep2 + symmetric island AR, I8G64 KV 1M or native f16 KV 262K.
# Any other model: conservative defaults, CUDA graphs off, KV pool sized by the engine unless KV_TOKENS is set.
# GGUF (0.0.5, README 11): MODEL_DIR holds the .gguf files (prepare-model.sh builds it). Qwen3.8-27B GSQ-RCO IQ3_S loads with its
#   vision projector (gguf-dense), Qwen3.8-Flash-Next GSQ-RCO IQ3_S loads from its two shards (gguf-moe); f16 KV cache, 4 GPUs.
#   DRY_RUN=1 prints the environment and the command and exits.
# When one GPU fails (out of memory, a crashed rank), the whole server exits with code 70 instead of hanging; this script starts
# it again (RESTART, at most RESTART_MAX times an hour) once it had been up, so a failure costs the requests in flight only.
# A start that never answers /health within STARTUP_TIMEOUT seconds is stopped with all its ranks and counts as such a failure.
# A running server whose engine sits in one step for STALL_REPORT seconds answers /health with 503; after STALL_STOP seconds every
# rank exits with code 70 on its own and the loop below restarts the server.
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/env.sh"

VISION="${VISION:-0}"
MODEL_DIR="${MODEL_DIR:-$PKG_DIR/model-$([ "$VISION" = 1 ] && echo vision || echo text)}"
TOPOLOGY="${TOPOLOGY:-auto}"
if [ -z "${GPUS:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPUS="$CUDA_VISIBLE_DEVICES"
  else
    case "$TOPOLOGY" in
      tp2) GPUS="0,1" ;;
      tp8|htp8) GPUS="0,1,2,3,4,5,6,7" ;;
      *) GPUS="0,1,2,3" ;;
    esac
  fi
fi
gpu_count="$(awk -F, '{print NF}' <<< "$GPUS")"
LISTEN_HOST="${LISTEN_HOST:-127.0.0.1}"
LISTEN_PORT="${LISTEN_PORT:-1234}"
LOG_DIR="${LOG_DIR:-$PKG_DIR/logs}"
RESTART="${RESTART:-1}"
RESTART_MAX="${RESTART_MAX:-5}"
# a cold first start reads every weight from disk; 0 waits forever
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
# one engine step (a prefill chunk, a decode step, a graph capture) is seconds long; 0 switches a limit off
STALL_REPORT="${STALL_REPORT:-120}"
STALL_STOP="${STALL_STOP:-600}"
STOP_GRACE_S=30

[ -f "$MODEL_DIR/config.json" ] || [ -n "$(gguf_models "$MODEL_DIR")" ]   || { echo "no model in $MODEL_DIR: set MODEL_DIR, or run ./prepare-model.sh SRC_DIR first" >&2; exit 1; }
FAMILY="$(model_family "$MODEL_DIR")"
# config.json is the single source of truth: a model-text dir has no vision_config
VISION=0
[ "$FAMILY" != swift ] || ! model_has_vision "$MODEL_DIR" || VISION=1

if [ "$FAMILY" = swift ]; then
  PROFILE="${PROFILE:-capacity}"
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
  GRAPHS_DEFAULT=1
  if [ "$TOPOLOGY" = auto ]; then
    if [ "$gpu_count" -eq 8 ]; then
      SWIFT_TOPOLOGY=htp8
    else
      SWIFT_TOPOLOGY=tp4
    fi
  else
    case "$TOPOLOGY" in
      tp4|tp8|htp8) SWIFT_TOPOLOGY="$TOPOLOGY" ;;
      *) echo "TOPOLOGY must be auto, tp4, tp8, or htp8, got $TOPOLOGY" >&2; exit 2 ;;
    esac
  fi
  if [ "$SWIFT_TOPOLOGY" = tp4 ] && [ "$gpu_count" -ne 4 ]; then
    echo "warning: TOPOLOGY=tp4 expects 4 GPUs, GPUS=$GPUS selects $gpu_count" >&2
  elif [ "$SWIFT_TOPOLOGY" != tp4 ] && [ "$gpu_count" -ne 8 ]; then
    echo "warning: TOPOLOGY=$SWIFT_TOPOLOGY expects 8 GPUs, GPUS=$GPUS selects $gpu_count" >&2
  fi
  case "$PROFILE" in
    capacity)
      CACHE_TYPE="${CACHE_TYPE:-i8g64}"
      MAX_SEQS="${MAX_SEQS:-8}"
      MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
      MTP_ENABLE="${MTP_ENABLE:-1}"
      case "$SWIFT_TOPOLOGY" in
        tp4)
          KV_TOKENS="${KV_TOKENS:-$([ "$VISION" = 1 ] && echo 131072 || echo 163840)}"
          PREFIX_CACHE_N="${PREFIX_CACHE_N:-12}"
          PREFILL_CHUNK="${PREFILL_CHUNK:-20480}"
          MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-20480}"
          MTP_N_PREDICT="${MTP_N_PREDICT:-$([ -n "${MTP_MODEL:-}" ] && echo 7 || echo 4)}"
          PREFILL_POLICY_DEFAULT="shortest-remaining"
          ;;
        tp8)
          KV_TOKENS="${KV_TOKENS:-$([ "$VISION" = 1 ] && echo 196608 || echo 262144)}"
          PREFIX_CACHE_N="${PREFIX_CACHE_N:-16}"
          PREFILL_CHUNK="${PREFILL_CHUNK:-8192}"
          MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
          MTP_N_PREDICT="${MTP_N_PREDICT:-$([ -n "${MTP_MODEL:-}" ] && echo 7 || echo 4)}"
          PREFILL_POLICY_DEFAULT="adaptive"
          ;;
        htp8)
          KV_TOKENS="${KV_TOKENS:-$([ "$VISION" = 1 ] && echo 196608 || echo 262144)}"
          PREFIX_CACHE_N="${PREFIX_CACHE_N:-16}"
          PREFILL_CHUNK="${PREFILL_CHUNK:-12288}"
          MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-12288}"
          MTP_N_PREDICT="${MTP_N_PREDICT:-$([ -n "${MTP_MODEL:-}" ] && echo 7 || echo 5)}"
          PREFILL_POLICY_DEFAULT="adaptive"
          ;;
      esac
      ;;
    speed)
      [ "$VISION" = 0 ] || { echo "PROFILE=speed leaves no memory for the vision tower: use PROFILE=capacity, or a model-text dir" >&2; exit 2; }
      CACHE_TYPE="${CACHE_TYPE:-native}"
      MTP_ENABLE="${MTP_ENABLE:-1}"
      MTP_N_PREDICT="${MTP_N_PREDICT:-$([ -n "${MTP_MODEL:-}" ] && echo 7 || echo 4)}"
      PREFILL_POLICY_DEFAULT="adaptive"
      if [ "$SWIFT_TOPOLOGY" = htp8 ]; then
        KV_TOKENS="${KV_TOKENS:-262144}"; MAX_SEQS="${MAX_SEQS:-8}"
        MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"; PREFIX_CACHE_N="${PREFIX_CACHE_N:-16}"
        PREFILL_CHUNK="${PREFILL_CHUNK:-12288}"; MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-12288}"
      else
        KV_TOKENS="${KV_TOKENS:-614400}"; MAX_SEQS="${MAX_SEQS:-4}"
        MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-4}"; PREFIX_CACHE_N="${PREFIX_CACHE_N:-12}"
        PREFILL_CHUNK="${PREFILL_CHUNK:-8192}"; MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
      fi
      ;;
    *) echo "PROFILE must be capacity or speed, got $PROFILE" >&2; exit 2 ;;
  esac
  if [ "${KV_AUTO:-0}" = 1 ]; then
    # README 4.6: idle use is BASE + 7104 B per token (I8G64), plus HEADROOM for load peaks and pictures
    [ "$CACHE_TYPE" = auto ] || [ "$CACHE_TYPE" = i8g64 ] || { echo "KV_AUTO=1 only knows the I8G64 cache of PROFILE=capacity" >&2; exit 2; }
    free_mib="$(nvidia-smi --id="$GPUS" --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
      | awk -F, '{f = $1 - $2; if (m == "" || f < m) m = f} END {print m + 0}')"
    base_mib=$((22500 + 50 * (MAX_SEQS - 16) + 880 * VISION))
    headroom_mib=$((3200 + 720 * VISION))
    KV_TOKENS=$(((free_mib - base_mib - headroom_mib) * 1048576 / 7104 / 4096 * 4096))
    [ "$KV_TOKENS" -ge 262144 ] || { echo "KV_AUTO: only $free_mib MiB free on the fullest GPU, $KV_TOKENS tokens would fit" >&2; exit 1; }
    echo "KV_AUTO: $free_mib MiB free on the fullest GPU -> KV_TOKENS=$KV_TOKENS" >&2
  fi
elif [ "$FAMILY" = qwen4-moe ]; then
  PROFILE="${PROFILE:-capacity}"
  GRAPHS_DEFAULT=1
  if [ "$TOPOLOGY" = auto ]; then
    if [ "$gpu_count" -eq 8 ]; then
      SWIFT_TOPOLOGY=htp8
    elif [ "$gpu_count" -eq 2 ]; then
      SWIFT_TOPOLOGY=tp2
    else
      SWIFT_TOPOLOGY=tp4
    fi
  else
    case "$TOPOLOGY" in
      tp2|tp4|tp8|htp8) SWIFT_TOPOLOGY="$TOPOLOGY" ;;
      *) echo "TOPOLOGY must be auto, tp2, tp4, tp8, or htp8, got $TOPOLOGY" >&2; exit 2 ;;
    esac
  fi
  case "$SWIFT_TOPOLOGY" in
    tp2) [ "$gpu_count" -eq 2 ] || echo "warning: TOPOLOGY=tp2 expects 2 GPUs, GPUS=$GPUS selects $gpu_count" >&2 ;;
    tp4) [ "$gpu_count" -eq 4 ] || echo "warning: TOPOLOGY=tp4 expects 4 GPUs, GPUS=$GPUS selects $gpu_count" >&2 ;;
    tp8|htp8) [ "$gpu_count" -eq 8 ] || echo "warning: TOPOLOGY=$SWIFT_TOPOLOGY expects 8 GPUs, GPUS=$GPUS selects $gpu_count" >&2 ;;
  esac
  MAX_SEQS="${MAX_SEQS:-8}"
  MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
  PREFIX_CACHE_N="${PREFIX_CACHE_N:-0}"
  MTP_ENABLE="${MTP_ENABLE:-$([ -n "${MTP_MODEL:-}" ] && echo 1 || echo 0)}"
  MTP_N_PREDICT="${MTP_N_PREDICT:-7}"
  PREFILL_POLICY_DEFAULT="adaptive"
  case "$SWIFT_TOPOLOGY" in
    tp2|tp8) PREFILL_CHUNK="${PREFILL_CHUNK:-8192}" ;;
    tp4|htp8) PREFILL_CHUNK="${PREFILL_CHUNK:-12288}" ;;
  esac
  MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-$PREFILL_CHUNK}"
  case "$PROFILE" in
    capacity)
      CACHE_TYPE="${CACHE_TYPE:-i8g64}"
      MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
      KV_TOKENS="${KV_TOKENS:-1048576}"
      ;;
    speed)
      CACHE_TYPE="${CACHE_TYPE:-native}"
      MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
      KV_TOKENS="${KV_TOKENS:-262144}"
      ;;
    *) echo "PROFILE must be capacity or speed, got $PROFILE" >&2; exit 2 ;;
  esac
elif is_gguf_family "$FAMILY"; then
  PROFILE="$FAMILY"
  # the f16 KV cache is what the GGUF paths were validated with; the pool is a size in MiB per GPU
  CACHE_TYPE="${CACHE_TYPE:-native}"
  KV_TOKENS=""
  KV_MB="${KV_MB:-}"
  MAX_SEQS="${MAX_SEQS:-4}"
  PREFIX_CACHE_N="${PREFIX_CACHE_N:-0}"
  GRAPHS_DEFAULT=1
  GGUF_FILES="$(gguf_models "$MODEL_DIR" | paste -sd';' -)"
  GGUF_PROJECTORS="$(gguf_projectors "$MODEL_DIR" | paste -sd';' -)"
  case "$FAMILY" in
    gguf-dense)
      # the pool and context of the 0.0.5 measurements: 9500 MiB holds four 128K prompts, 132096 = 128K prompt plus the output
      KV_MB="${KV_MB:-9500}"
      MAX_SEQ_LEN="${MAX_SEQ_LEN:-132096}"
      [ -n "$GGUF_PROJECTORS" ] || { echo "$MODEL_DIR has no mmproj*.gguf: the engine loads this architecture only with its vision projector" >&2; exit 1; }
      [ -f "$MODEL_DIR/config.json" ] || { echo "$MODEL_DIR has no config.json of the original model: run ./prepare-model.sh with its config files, README 11.2" >&2; exit 1; }
      VISION=1
      if [ "$CACHE_TYPE" = i8g64 ]; then
        GRAPHS_DEFAULT=0
        case "${MISTRALRS_CUDA_GRAPHS:-0}" in
          0|false|FALSE|no|off) ;;
          *) echo "gguf-dense I8G64 requires MISTRALRS_CUDA_GRAPHS=0 (eager decode)" >&2; exit 2 ;;
        esac
      fi
      ;;
    gguf-moe)
      # 7600 MiB is the pool of the 0.0.5 measurements (610,336 tokens); one 256K request fits in it
      KV_MB="${KV_MB:-7600}"
      MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
      [ -z "$GGUF_PROJECTORS" ] || VISION=1
      FLASH_PREFILL_DEFAULT=0
      if [ "$CACHE_TYPE" = i8g64 ] || { [ "$CACHE_TYPE" = auto ] && [ "${MISTRALRS_V100_QSA_RAW_TAIL-1}" = 1 ]; }; then
        FLASH_PREFILL_DEFAULT=1
        [ "${MISTRALRS_V100_FLASH_PREFILL:-1}" != 0 ] || {
          echo "gguf-moe I8G64 requires MISTRALRS_V100_FLASH_PREFILL=1" >&2; exit 2;
        }
      fi
      ;;
    *)
      [ "${ALLOW_UNTESTED_GGUF:-0}" = 1 ] || { echo "GGUF architecture of $MODEL_DIR has not been tested with this build (README 11.1); ALLOW_UNTESTED_GGUF=1 tries it anyway" >&2; exit 2; }
      KV_MB="${KV_MB:-4096}"
      MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
      ;;
  esac
else
  PROFILE=generic
  CACHE_TYPE="${CACHE_TYPE:-auto}"
  KV_TOKENS="${KV_TOKENS:-}"
  MAX_SEQS="${MAX_SEQS:-8}"
  MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
  PREFIX_CACHE_N="${PREFIX_CACHE_N:-0}"
  GRAPHS_DEFAULT=0
fi

mkdir -p "$LOG_DIR"
if [ "${1:-}" = "--daemon" ]; then
  setsid nohup "$0" > "$LOG_DIR/serve.log" 2>&1 < /dev/null &
  echo "started, pid $!, log $LOG_DIR/serve.log; wait for: curl http://127.0.0.1:$LISTEN_PORT/health"
  exit 0
fi

[ -x "$BIN" ] || { echo "$BIN is missing or not executable" >&2; exit 1; }
if [ "$FAMILY" = generic ] && [ "$gpu_count" -ne 4 ]; then
  echo "note: only 4 GPUs have been tried with other models, GPUS=$GPUS selects $gpu_count" >&2
fi

export CUDA_VISIBLE_DEVICES="$GPUS"
export MISTRALRS_CUDA_GRAPHS="${MISTRALRS_CUDA_GRAPHS:-$GRAPHS_DEFAULT}"
export MISTRALRS_V100_WORKER_LOG_DIR="${MISTRALRS_V100_WORKER_LOG_DIR:-$LOG_DIR}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export MISTRALRS_ENGINE_STALL_REPORT_S="$STALL_REPORT"
export MISTRALRS_ENGINE_STALL_STOP_S="$STALL_STOP"
if [ "$FAMILY" = swift ] || [ "$FAMILY" = qwen4-moe ]; then
  export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
  export MISTRALRS_V100="${MISTRALRS_V100:-1}"
  # PLE pinned in host RAM (no DEVICEMAP) avoids strict VT-d IOMMU DMAR faults.
  export MISTRALRS_V100_PLE_MAP="${MISTRALRS_V100_PLE_MAP:-0}"
  export MISTRALRS_V100_PUSH_ALLREDUCE="${MISTRALRS_V100_PUSH_ALLREDUCE:-1}"
  export MISTRALRS_V100_P2P_RS_AG="${MISTRALRS_V100_P2P_RS_AG:-0}"
  export MISTRALRS_V100_P2P_RS_HC_COMBINE="${MISTRALRS_V100_P2P_RS_HC_COMBINE:-0}"
  export MISTRALRS_PREFILL_POLICY="${MISTRALRS_PREFILL_POLICY:-$PREFILL_POLICY_DEFAULT}"
  export MISTRALRS_V100_GDN_FAST_RING="${MISTRALRS_V100_GDN_FAST_RING:-1}"
  export MISTRALRS_V100_GDN_LEAPQUANT="${MISTRALRS_V100_GDN_LEAPQUANT:-0}"
  export MISTRALRS_V100_DENSE_W8="${MISTRALRS_V100_DENSE_W8:-1}"
  export MISTRALRS_V100_SHARDED_VERIFY_HEAD="${MISTRALRS_V100_SHARDED_VERIFY_HEAD:-1}"
  export MISTRALRS_PAGED_SWAP_MIB="${MISTRALRS_PAGED_SWAP_MIB:-0}"
  export MISTRALRS_PAGED_L2_CACHE_MIB="${MISTRALRS_PAGED_L2_CACHE_MIB:-0}"
  export MISTRALRS_POOL_WASH_FRAG_MIB="${MISTRALRS_POOL_WASH_FRAG_MIB:-1280}"
  export MISTRALRS_POOL_WASH_AVAIL_MIB="${MISTRALRS_POOL_WASH_AVAIL_MIB:-2048}"
  export MISTRALRS_POOL_WASH_HARD_AVAIL_MIB="${MISTRALRS_POOL_WASH_HARD_AVAIL_MIB:-1024}"
  export MISTRALRS_POOL_WASH_TOKENS="${MISTRALRS_POOL_WASH_TOKENS:-50000000}"
  export MISTRALRS_VRAM_ADMISSION_MARGIN_MIB="${MISTRALRS_VRAM_ADMISSION_MARGIN_MIB:-768}"
  if [ "$FAMILY" = qwen4-moe ]; then
    if [ "$SWIFT_TOPOLOGY" = tp2 ]; then
      export MISTRALRS_V100_PLE_RESIDENT="${MISTRALRS_V100_PLE_RESIDENT:-0}"
      export MISTRALRS_V100_HC_W8="${MISTRALRS_V100_HC_W8:-1}"
    else
      export MISTRALRS_V100_PLE_RESIDENT="${MISTRALRS_V100_PLE_RESIDENT:-auto}"
    fi
  fi
  case "$SWIFT_TOPOLOGY" in
    htp8)
      export QWEN_HIERARCHICAL_TP8="${QWEN_HIERARCHICAL_TP8:-1}"
      export MISTRALRS_V100_ISLAND_AR="${MISTRALRS_V100_ISLAND_AR:-1}"
      export MISTRALRS_V100_ISLAND_ALLREDUCE="${MISTRALRS_V100_ISLAND_ALLREDUCE:-1}"
      export MISTRALRS_V100_ISLAND_AR_COMPRESS="${MISTRALRS_V100_ISLAND_AR_COMPRESS:-1}"
      export MISTRALRS_V100_ISLAND_AR_PREFILL_BITS="${MISTRALRS_V100_ISLAND_AR_PREFILL_BITS:-4}"
      export MISTRALRS_V100_ISLAND_AR_ZC_INT8="${MISTRALRS_V100_ISLAND_AR_ZC_INT8:-1}"
      export MISTRALRS_V100_QWEN4_MOE_MODE="${MISTRALRS_V100_QWEN4_MOE_MODE:-hybrid_ep2}"
      export MISTRALRS_V100_QWEN4_COMM_OVERLAP="${MISTRALRS_V100_QWEN4_COMM_OVERLAP:-1}"
      if [ "$FAMILY" = qwen4-moe ] || [ -n "${MTP_MODEL:-}" ]; then
        unset MISTRALRS_V100_MTP5_EMA || true
      else
        export MISTRALRS_V100_MTP5_EMA="${MISTRALRS_V100_MTP5_EMA:-1}"
      fi
      ;;
    tp8)
      export QWEN_HIERARCHICAL_TP8="${QWEN_HIERARCHICAL_TP8:-0}"
      export MISTRALRS_V100_ISLAND_AR="${MISTRALRS_V100_ISLAND_AR:-0}"
      export MISTRALRS_V100_ISLAND_ALLREDUCE="${MISTRALRS_V100_ISLAND_ALLREDUCE:-0}"
      export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
      unset MISTRALRS_V100_MTP5_EMA || true
      ;;
    tp2|tp4)
      unset QWEN_HIERARCHICAL_TP8 MISTRALRS_V100_ISLAND_AR MISTRALRS_V100_ISLAND_ALLREDUCE MISTRALRS_V100_QWEN4_MOE_MODE MISTRALRS_V100_MTP5_EMA || true
      ;;
  esac
  if [ -n "${MTP_MODEL:-}" ] && [ "${MTP_ENABLE:-0}" = 1 ]; then
    export MISTRALRS_V100_DFLASH_GRAPHS="${MISTRALRS_V100_DFLASH_GRAPHS:-1}"
    export MISTRALRS_DRAFTER_CAUSAL="${MISTRALRS_DRAFTER_CAUSAL:-auto}"
    export MISTRALRS_DRAFTER_TP="${MISTRALRS_DRAFTER_TP:-1}"
    export MISTRALRS_DRAFTER_W8="${MISTRALRS_DRAFTER_W8:-1}"
  fi
fi
if is_gguf_family "$FAMILY"; then
  # the environment of the 0.0.5 GGUF runs (README 11.3); the routes are policy values, see mistralrs-quant/src/gguf/capability.rs
  export MISTRALRS_V100=1
  export MISTRALRS_V100_GGUF_IQ="${MISTRALRS_V100_GGUF_IQ:-tensorcore-gemv-all}"
  export MISTRALRS_V100_GGUF_PREFILL="${MISTRALRS_V100_GGUF_PREFILL:-tile}"
  export MISTRALRS_V100_GGUF_Q8="${MISTRALRS_V100_GGUF_Q8:-reference}"
  export MISTRALRS_NO_NCCL="${MISTRALRS_NO_NCCL:-0}"
  export MISTRALRS_V100_PUSH_ALLREDUCE="${MISTRALRS_V100_PUSH_ALLREDUCE:-1}"
  case "$FAMILY" in
    gguf-dense)
      # every format of the model's dense tensors must be admitted: a format missing from this list falls back to a dequantize + cuBLAS path
      unset MISTRALRS_V100_GGUF_IQ_TYPES
      export MISTRALRS_V100_QWEN35_DENSE_VOCAB_TP="${MISTRALRS_V100_QWEN35_DENSE_VOCAB_TP:-1}"
      ;;
    gguf-moe)
      export MISTRALRS_V100_GGUF_IQ_TYPES="${MISTRALRS_V100_GGUF_IQ_TYPES:-IQ4_NL,Q2_0,Q6_K,Q4_K,Q5_K,IQ4_XS,IQ2_S,IQ3_XXS,IQ3_S}"
      export MISTRALRS_V100_FLASH_PREFILL="${MISTRALRS_V100_FLASH_PREFILL:-$FLASH_PREFILL_DEFAULT}"
      export MISTRALRS_V100_PLE_MAP="${MISTRALRS_V100_PLE_MAP:-1}"
      ulimit -l unlimited 2> /dev/null || true
      ;;
  esac
fi

if is_gguf_family "$FAMILY"; then
  cmd=("$BIN" serve -p "$LISTEN_PORT" --host "$LISTEN_HOST" -f "$GGUF_FILES" --dtype f16 --paged-attn on --pa-cache-type "$CACHE_TYPE"
    --pa-memory-mb "$KV_MB" --max-model-len "$MAX_SEQ_LEN" --max-seqs "$MAX_SEQS" --prefix-cache-n "$PREFIX_CACHE_N")
  if [ -n "$GGUF_PROJECTORS" ]; then
    cmd+=(--mmproj "$GGUF_PROJECTORS")
    [ "$FAMILY" = gguf-moe ] || cmd+=(--tok-model-id "$MODEL_DIR")
  fi
else
  cmd=("$BIN" serve -p "$LISTEN_PORT" --host "$LISTEN_HOST" -m "$MODEL_DIR" --dtype f16 --pa-cache-type "$CACHE_TYPE"
    --max-seq-len "$MAX_SEQ_LEN" --max-batch-size "${MAX_BATCH_SIZE:-1}" --max-seqs "$MAX_SEQS"
    --prefix-cache-n "$PREFIX_CACHE_N" --max-prefill-chunk-tokens "${PREFILL_CHUNK:-4096}")
  [ "$FAMILY" != qwen4-moe ] || cmd+=(--max-model-len "$MAX_SEQ_LEN")
  [ -z "${MAX_BATCHED_TOKENS:-}" ] || cmd+=(--max-num-batched-tokens "$MAX_BATCHED_TOKENS")
  [ -z "$KV_TOKENS" ] || cmd+=(--pa-context-len "$KV_TOKENS")
  if [ "$FAMILY" = swift ] && [ "${MTP_ENABLE:-0}" = 1 ]; then
    if [ -n "${MTP_MODEL:-}" ]; then
      cmd+=(--mtp-model "$MTP_MODEL" --mtp-n-predict "${MTP_N_PREDICT:-7}")
    else
      cmd+=(--mtp --mtp-n-predict "${MTP_N_PREDICT:-4}")
    fi
  elif [ "$FAMILY" = qwen4-moe ] && [ "${MTP_ENABLE:-0}" = 1 ] && [ -n "${MTP_MODEL:-}" ]; then
    cmd+=(--mtp-model "$MTP_MODEL" --mtp-n-predict "${MTP_N_PREDICT:-7}")
  fi
  # bounded bytes instead of the default 32 entries; the cap counts toward the startup memory check
  [ "$VISION" = 0 ] || cmd+=(--encoder-cache-memory-mb "${ENCODER_CACHE_MB:-256}")
fi
[ -z "${CPU_LIST:-}" ] || cmd=(taskset -c "$CPU_LIST" "${cmd[@]}")
# shellcheck disable=SC2206
[ -z "${EXTRA_ARGS:-}" ] || cmd+=($EXTRA_ARGS)

case "$STARTUP_TIMEOUT" in
  '' | *[!0-9]*) echo "STARTUP_TIMEOUT must be a number of seconds (0 = no limit), got $STARTUP_TIMEOUT" >&2; exit 2 ;;
esac
for limit in "$STALL_REPORT" "$STALL_STOP"; do
  case "$limit" in
    '' | *[!0-9]*) echo "STALL_REPORT and STALL_STOP must be numbers of seconds (0 = off), got '$STALL_REPORT' and '$STALL_STOP'" >&2; exit 2 ;;
  esac
done
if is_gguf_family "$FAMILY"; then kv_label="kv_pool_mib=$KV_MB"; else kv_label="kv_tokens=${KV_TOKENS:-auto}"; fi
topo_label=""
if [ "$FAMILY" = swift ] || [ "$FAMILY" = qwen4-moe ]; then topo_label=" topology=$SWIFT_TOPOLOGY"; fi
echo "family=$FAMILY profile=$PROFILE$topo_label vision=$VISION kv_cache=$CACHE_TYPE $kv_label max_seqs=$MAX_SEQS cuda_graphs=$MISTRALRS_CUDA_GRAPHS gpus=$GPUS listen=$LISTEN_HOST:$LISTEN_PORT model=$MODEL_DIR restart=$RESTART startup_timeout=$STARTUP_TIMEOUT stall_report=$STALL_REPORT stall_stop=$STALL_STOP" >&2
if [ "${DRY_RUN:-0}" = 1 ]; then
  env | grep -E '^(MISTRALRS_|CUDA_|NCCL_|QWEN_)' | sort
  printf '%q ' "${cmd[@]}"
  echo
  exit 0
fi
[ "$RESTART" = 1 ] || [ "$STARTUP_TIMEOUT" != 0 ] || exec "${cmd[@]}"

# Supervisor: stop.sh sends TERM here first, which ends the loop and is passed on to the server.
SUPERVISOR_PID_FILE="$LOG_DIR/supervisor.pid"
echo $$ > "$SUPERVISOR_PID_FILE"
health_host="$LISTEN_HOST"
[ "$health_host" != 0.0.0.0 ] || health_host=127.0.0.1
stopping=0
server=0
trap 'stopping=1; [ "$server" = 0 ] || kill -TERM "$server" 2> /dev/null' TERM INT
restarts=0
window_start="$(date +%s)"

# the server runs in its own process group with the rank workers it spawns: TERM them all, KILL what is left after the grace
stop_group() {
  kill -TERM -- "-$1" 2> /dev/null || return 0
  for _ in $(seq 1 "$STOP_GRACE_S"); do
    kill -0 -- "-$1" 2> /dev/null || return 0
    sleep 1
  done
  kill -KILL -- "-$1" 2> /dev/null || true
}

while :; do
  ready="$LOG_DIR/.ready.$$"
  stuck="$LOG_DIR/.stuck.$$"
  rm -f "$ready" "$stuck"
  setsid "${cmd[@]}" &
  server=$!
  (
    started="$(date +%s)"
    while kill -0 "$server" 2> /dev/null; do
      if curl -s -o /dev/null --max-time 2 "http://$health_host:$LISTEN_PORT/health"; then : > "$ready"; exit 0; fi
      if [ "$STARTUP_TIMEOUT" != 0 ] && [ $(($(date +%s) - started)) -ge "$STARTUP_TIMEOUT" ]; then
        : > "$stuck"
        echo "$(date '+%F %T') startup stuck: no answer on /health ${STARTUP_TIMEOUT} s after start (STARTUP_TIMEOUT), stopping the server and all its ranks; see $LOG_DIR/worker-*.log" >&2
        kill -TERM -- "-$server" 2> /dev/null
        exit 0
      fi
      sleep 5
    done
  ) &
  watcher=$!
  rc=0
  wait "$server" || rc=$?
  # a trapped signal interrupts wait; wait again for the server's own exit status
  while kill -0 "$server" 2> /dev/null; do
    rc=0
    wait "$server" || rc=$?
  done
  kill "$watcher" 2> /dev/null || true
  wait "$watcher" 2> /dev/null || true
  # a rank that outlived the master (or ignored the stuck start's TERM) would hold its GPU memory against the next start
  stop_group "$server"
  was_ready=0
  [ ! -f "$ready" ] || was_ready=1
  was_stuck=0
  [ ! -f "$stuck" ] || { was_stuck=1; rc="$GROUP_FAIL_STOP_EXIT"; }
  rm -f "$ready" "$stuck"
  # an exit before /health ever answered is a startup problem a restart would only repeat; a stuck start can be transient
  if [ "$stopping" = 1 ] || [ "$RESTART" != 1 ] \
    || { [ "$was_stuck" = 0 ] && { [ "$rc" != "$GROUP_FAIL_STOP_EXIT" ] || [ "$was_ready" = 0 ]; }; }; then
    rm -f "$SUPERVISOR_PID_FILE"
    exit "$rc"
  fi
  now="$(date +%s)"
  if [ $((now - window_start)) -ge 3600 ]; then
    restarts=0
    window_start="$now"
  fi
  restarts=$((restarts + 1))
  if [ "$restarts" -gt "$RESTART_MAX" ]; then
    echo "$(date '+%F %T') server failed again (exit $rc), $RESTART_MAX restarts within an hour already: giving up" >&2
    rm -f "$SUPERVISOR_PID_FILE"
    exit "$rc"
  fi
  if [ "$was_stuck" = 1 ]; then
    echo "$(date '+%F %T') the stuck start was stopped; restart $restarts of $RESTART_MAX in 10 s" >&2
  else
    echo "$(date '+%F %T') a GPU rank failed and the server stopped (exit $rc, see $LOG_DIR/worker-*.log); restart $restarts of $RESTART_MAX in 10 s" >&2
  fi
  sleep 10
  [ "$stopping" = 0 ] || { rm -f "$SUPERVISOR_PID_FILE"; exit "$rc"; }
done
