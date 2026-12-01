#!/usr/bin/env bash
# start-dsv41-mxfp4.sh: v0.1.3 Wave 3C optimal 8-GPU Hierarchical TP8 (HTP8) launcher
# for HuggingFace DeepSeek-V4.1-Flash MXFP4 (full or REAP-pruned) on 8x V100-SXM2-32GB.
#
# Required env vars:
#   MODEL_DIR   path to HF MXFP4 model directory (with config.json & safetensors)
# Optional env vars:
#   BIN=/path/to/mistralrs                  (default: ./target/release/mistralrs or PATH)
#   GPUS=0,1,2,3,4,5,6,7                    (8 physical GPU indices across two 4-GPU NVLink islands)
#   LISTEN_HOST=0.0.0.0                     LISTEN_PORT=8196
#   SERVED_MODEL_NAME=DeepSeek-V4.1-Flash-MXFP4
#   MAX_MODEL_LEN=262144                    MAX_SEQS=8
#   DSV41_ENGRAM_SHARED_CACHE_GIB=64        (cross-process /dev/shm Engram RowCache in GiB; 0 to disable)
#   DSV41_ENGRAM_IO_WORKERS=16              (parallel pread workers for Engram table)
#   HOT_EXPERTS_PER_LAYER=128               (resident GPU hot experts per layer; 128 for REAP256 / adjust for VRAM)
#   KV_L1_MIB=512                           KV_L2_MIB=1024
#   LOG_DIR=./logs-dsv41-mxfp4              CPU_LIST= (optional taskset range, e.g. 0-47)
#   LIB_DIRS= (optional extra LD_LIBRARY_PATH entries, e.g. /usr/local/cuda-12.8/lib64)
#   DRY_RUN=1 (print resolved command without starting)
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-}
if [ -z "$MODEL_DIR" ] || [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "start-dsv41-mxfp4.sh: set MODEL_DIR to a valid HF DeepSeek-V4.1-Flash MXFP4 directory" >&2
  exit 2
fi

BIN=${BIN:-}
if [ -z "$BIN" ]; then
  if [ -x "./target/release/mistralrs" ]; then
    BIN="./target/release/mistralrs"
  elif command -v mistralrs >/dev/null 2>&1; then
    BIN="$(command -v mistralrs)"
  else
    echo "start-dsv41-mxfp4.sh: BIN not found (build mistralrs or pass BIN=/path/to/mistralrs)" >&2
    exit 2
  fi
fi

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
LISTEN_HOST=${LISTEN_HOST:-0.0.0.0}
LISTEN_PORT=${LISTEN_PORT:-8196}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-MXFP4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
MAX_SEQS=${MAX_SEQS:-8}
CHUNK_TOKENS=${CHUNK_TOKENS:-4096}
HOT_EXPERTS_PER_LAYER=${HOT_EXPERTS_PER_LAYER:-128}
KV_L1_MIB=${KV_L1_MIB:-512}
KV_L2_MIB=${KV_L2_MIB:-1024}
LOG_DIR=${LOG_DIR:-./logs-dsv41-mxfp4}
CPU_LIST=${CPU_LIST:-}
LIB_DIRS=${LIB_DIRS:-}
DRY_RUN=${DRY_RUN:-0}

mkdir -p "${LOG_DIR}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPUS}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
if [ -n "${LIB_DIRS}" ]; then
  export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export MIMALLOC_PURGE_DELAY="${MIMALLOC_PURGE_DELAY:-0}"

# Core SM70 + Hierarchical TP8 (HTP8) + Wave 3A/3B/3C kernels
export MISTRALRS_V100=1
export MISTRALRS_V100_DENSE_W8="${MISTRALRS_V100_DENSE_W8:-1}"
export MISTRALRS_V100_ISLAND_AR="${MISTRALRS_V100_ISLAND_AR:-1}"
export MISTRALRS_V100_ISLAND_AR_PREFILL_BITS="${MISTRALRS_V100_ISLAND_AR_PREFILL_BITS:-8}"
export MISTRALRS_V100_PUSH_ALLREDUCE="${MISTRALRS_V100_PUSH_ALLREDUCE:-1}"
export MISTRALRS_V100_DSV41_CED="${MISTRALRS_V100_DSV41_CED:-1}"
export MISTRALRS_V100_DSV41_INTERLEAVED_PREFILL="${MISTRALRS_V100_DSV41_INTERLEAVED_PREFILL:-1}"
export MISTRALRS_V100_DSV41_BATCHED_DECODE="${MISTRALRS_V100_DSV41_BATCHED_DECODE:-1}"
export MISTRALRS_V100_DSV41_RAGGED_DECODE="${MISTRALRS_V100_DSV41_RAGGED_DECODE:-1}"
export MISTRALRS_V100_DSV41_PACKED_MAIN_KV="${MISTRALRS_V100_DSV41_PACKED_MAIN_KV:-1}"
export MISTRALRS_V100_DSV41_PACKED_INDEX_K="${MISTRALRS_V100_DSV41_PACKED_INDEX_K:-1}"
export MISTRALRS_V100_DSV41_SHARED_INDEX_SCRATCH="${MISTRALRS_V100_DSV41_SHARED_INDEX_SCRATCH:-1}"
export MISTRALRS_V100_DSV41_SHARED_HC_INDEX_SCRATCH="${MISTRALRS_V100_DSV41_SHARED_HC_INDEX_SCRATCH:-1}"

# Wave 3C Shared Cross-Process /dev/shm Engram Cache + Pair-Split Dedup + Post-Load Scale mlock
export DSV41_ENGRAM_SHARED_CACHE_GIB="${DSV41_ENGRAM_SHARED_CACHE_GIB:-64}"
export DSV41_ENGRAM_PAIR_SPLIT="${DSV41_ENGRAM_PAIR_SPLIT:-1}"
export DSV41_ENGRAM_IO_WORKERS="${DSV41_ENGRAM_IO_WORKERS:-16}"
export DSV41_ENGRAM_SCALE_MMAP="${DSV41_ENGRAM_SCALE_MMAP:-1}"

# 4-Layer VRAM Guard & Pool Wash
export DSV41_KV_IDLE_MIB="${DSV41_KV_IDLE_MIB:-512}"
export DSV41_VRAM_REDLINE_MIB="${DSV41_VRAM_REDLINE_MIB:-2048}"
export DSV41_CHUNK_SOFT_MIB="${DSV41_CHUNK_SOFT_MIB:-2560}"
export DSV41_CHUNK_HARD_MIB="${DSV41_CHUNK_HARD_MIB:-1536}"
export MISTRALRS_POOL_WASH_FRAG_MIB="${MISTRALRS_POOL_WASH_FRAG_MIB:-1280}"
export MISTRALRS_POOL_WASH_AVAIL_MIB="${MISTRALRS_POOL_WASH_AVAIL_MIB:-2048}"
export MISTRALRS_POOL_WASH_HARD_AVAIL_MIB="${MISTRALRS_POOL_WASH_HARD_AVAIL_MIB:-1024}"
export MISTRALRS_POOL_WASH_TOKENS="${MISTRALRS_POOL_WASH_TOKENS:-50000000}"
export MISTRALRS_VRAM_ADMISSION_MARGIN_MIB="${MISTRALRS_VRAM_ADMISSION_MARGIN_MIB:-768}"
export MISTRALRS_POOL_DRAIN_TIMEOUT_SECS="${MISTRALRS_POOL_DRAIN_TIMEOUT_SECS:-30}"
export MISTRALRS_POOL_WASH_COOLDOWN_SECS="${MISTRALRS_POOL_WASH_COOLDOWN_SECS:-60}"

# Hierarchical TP8 & Threading
export DSV41_HIERARCHICAL_TP8=1
export DSV41_HF_OPTIONS="${DSV41_HF_OPTIONS:-kv_l1_mib=${KV_L1_MIB},kv_l2_mib=${KV_L2_MIB},hot_experts_per_layer=${HOT_EXPERTS_PER_LAYER},dspark=false,hierarchical_tp8=true}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-6}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKIO_WORKER_THREADS="${TOKIO_WORKER_THREADS:-4}"
export MISTRALRS_V100_WORKER_LOG_DIR="${LOG_DIR}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export RUST_LOG="${RUST_LOG:-info,dsv41_memory=info,dsv41_batch=info,mistralrs_quant=info,mistralrs_core=info}"

CMD=()
if [ -n "${CPU_LIST}" ]; then
  CMD+=(taskset -c "${CPU_LIST}")
fi
CMD+=(
  "${BIN}"
  --v100 on
  --deepseek41 "attention=fast,ffn=fast,decode=graph,chunk=${CHUNK_TOKENS}"
  serve
  -p "${LISTEN_PORT}"
  --host "${LISTEN_HOST}"
  -m "${MODEL_DIR}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --dtype f16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-seq-len "${MAX_MODEL_LEN}"
  --max-batch-size "${MAX_SEQS}"
  --max-seqs "${MAX_SEQS}"
)

if [ "${DRY_RUN}" = "1" ]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
