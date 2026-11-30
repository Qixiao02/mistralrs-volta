#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/env.sh"

die() { echo "error: $*" >&2; exit 2; }

if [ "${1:-}" = --help ]; then
  echo "usage: SHARDS='part1.gguf;part2.gguf;part3.gguf;part4.gguf' MMPROJ=mmproj.gguf ./start-dsv41.sh"
  echo "full40 DeepSeek-V4.1 IQ2_XXS on four V100 32GB GPUs; see README.md section 12."
  echo "DSV41_MEMORY=standard|compact, DSV41_HOST_EXPERTS_FROM=0, DSV41_HOST_CACHE_SLOTS=288"
  echo "DSV41_MAX_MODEL_LEN=33792, DSV41_MAX_SEQS=8, DSV41_DISABLE_THP=1 (0 opts out)"
  exit 0
fi
[ "$#" -eq 0 ] || die "unexpected arguments; see --help"
command -v python3 > /dev/null 2>&1 || die "python3 is required to read the GGUF metadata"
[ -n "${SHARDS:-}" ] || die "set SHARDS to the four model shards, separated by semicolons"
case "$SHARDS" in ';'*|*';;'*|*';') die "SHARDS contains an empty path" ;; esac
IFS=';' read -r -a shards <<< "$SHARDS"
[ "${#shards[@]}" -eq 4 ] || die "SHARDS must contain exactly four model shards"
for ((i = 0; i < ${#shards[@]}; i++)); do
  [ -f "${shards[$i]}" ] && [ -r "${shards[$i]}" ] || die "model shard is not readable: ${shards[$i]}"
  for ((j = 0; j < i; j++)); do
    [ ! "${shards[$i]}" -ef "${shards[$j]}" ] || die "SHARDS contains the same file twice"
  done
done
[ "$(gguf_arch "${shards[0]}")" = deepseek41 ] || die "the first shard must have general.architecture=deepseek41"
engram="$(gguf_string "${shards[0]}" deepseek41.engram.file)"
case "$engram" in ''|.|..|*/*|*\\*) die "the model must name an adjacent Engram file in deepseek41.engram.file" ;; esac
engram="$(dirname "${shards[0]}")/$engram"
[ -f "$engram" ] && [ -r "$engram" ] || die "Engram sidecar is not readable: $engram"
[ -n "${MMPROJ:-}" ] || die "set MMPROJ to the DeepSeek-V4.1 vision projector"
[ -f "$MMPROJ" ] && [ -r "$MMPROJ" ] || die "vision projector is not readable: $MMPROJ"
[ -x "$BIN" ] || die "$BIN is missing or not executable"

GPUS="${GPUS:-0,1,2,3}"
case "$GPUS" in ','*|*',,'*|*',') die "GPUS contains an empty index" ;; esac
IFS=, read -r -a gpu_ids <<< "$GPUS"
[ "${#gpu_ids[@]}" -eq 4 ] || die "GPUS must select exactly four V100 32GB GPUs"
declare -A selected=()
for id in "${gpu_ids[@]}"; do
  [[ "$id" =~ ^(0|[1-9][0-9]*)$ ]] || die "GPUS must contain numeric GPU indices"
  [ -z "${selected[$id]:-}" ] || die "GPUS contains a duplicate index"
  selected[$id]=1
done
LISTEN_HOST="${LISTEN_HOST:-127.0.0.1}"
LISTEN_PORT="${LISTEN_PORT:-1234}"
LOG_DIR="${LOG_DIR:-$PKG_DIR/logs-dsv41}"
DSV41_MEMORY="${DSV41_MEMORY-standard}"
DSV41_HOST_EXPERTS_FROM="${DSV41_HOST_EXPERTS_FROM-0}"
DSV41_HOST_CACHE_SLOTS="${DSV41_HOST_CACHE_SLOTS-288}"
DSV41_MAX_MODEL_LEN="${DSV41_MAX_MODEL_LEN-33792}"
DSV41_MAX_SEQS="${DSV41_MAX_SEQS-8}"
DSV41_DISABLE_THP="${DSV41_DISABLE_THP-1}"
case "$DSV41_MEMORY" in standard|compact) ;; *) die "DSV41_MEMORY must be standard or compact" ;; esac
[[ "$DSV41_HOST_EXPERTS_FROM" =~ ^[0-9]+$ ]] || die "DSV41_HOST_EXPERTS_FROM must be an unsigned integer"
for name in DSV41_HOST_CACHE_SLOTS DSV41_MAX_MODEL_LEN DSV41_MAX_SEQS; do
  value="${!name}"
  [[ "$value" =~ ^[0-9]+$ && "$value" =~ [1-9] ]] || die "$name must be a positive integer"
done
case "$DSV41_DISABLE_THP" in 0|1) ;; *) die "DSV41_DISABLE_THP must be 0 or 1" ;; esac
if [ "$DSV41_DISABLE_THP" = 1 ]; then
  [ -r "$PKG_DIR/run_without_thp.py" ] || die "process THP helper is missing: $PKG_DIR/run_without_thp.py"
fi
SPEC="attention=fast,ffn=fast,decode=graph,memory=$DSV41_MEMORY,host-experts-from=$DSV41_HOST_EXPERTS_FROM,host-cache=device,host-cache-slots=$DSV41_HOST_CACHE_SLOTS,chunk=64,vision=f16"

export CUDA_VISIBLE_DEVICES="$GPUS" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=LAZY
export MISTRALRS_V100=1 MISTRALRS_V100_GGUF_IQ=tensorcore-gemv-all
export MISTRALRS_V100_GGUF_IQ_TYPES=IQ1_M,IQ2_XXS,IQ2_XS,Q5_K
export MISTRALRS_V100_GGUF_PREFILL=tile MISTRALRS_V100_GGUF_Q8=reference MISTRALRS_V100_FLASH_PREFILL=0
export MISTRALRS_CUDA_GRAPHS=0 MISTRALRS_NO_NCCL=0 MISTRALRS_V100_PUSH_ALLREDUCE=1
export MISTRALRS_V100_WORKER_LOG_DIR="$LOG_DIR"
cmd=("$BIN" --deepseek41 "$SPEC" serve --host "$LISTEN_HOST" -p "$LISTEN_PORT" -f "$SHARDS" --mmproj "$MMPROJ"
  --max-model-len "$DSV41_MAX_MODEL_LEN" --max-seqs "$DSV41_MAX_SEQS" --prefix-cache-n 0)
if [ "$DSV41_DISABLE_THP" = 1 ]; then
  cmd=(python3 "$PKG_DIR/run_without_thp.py" "${cmd[@]}")
fi
echo "DeepSeek-V4.1 full40 TP4, GPUs=$GPUS, memory=$DSV41_MEMORY, host-from=$DSV41_HOST_EXPERTS_FROM, device cache=$DSV41_HOST_CACHE_SLOTS, maxlen=$DSV41_MAX_MODEL_LEN, maxseqs=$DSV41_MAX_SEQS, disable_thp=$DSV41_DISABLE_THP, chunk=64, single-token graphs, listen=$LISTEN_HOST:$LISTEN_PORT" >&2
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf '%q ' "${cmd[@]}"
  echo
  exit 0
fi
mkdir -p "$LOG_DIR"
exec "${cmd[@]}"
