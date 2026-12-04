#!/usr/bin/env bash
# Checks the machine before the first start. Exit code 1 when something blocks the server, warnings do not.
# Uses the same GPUS, MODEL_DIR and LISTEN_PORT knobs as start.sh. Swift takes 4 or 8 GPUs; Qwen4-35B-A3B takes 2, 4, or 8 GPUs.
# GGUF model directories (Qwen3.8-27B or Qwen3.8-Flash-Next GSQ-RCO IQ3_S, README 11) are recognized by their *.gguf files.
. "$(dirname "$(readlink -f "$0")")/env.sh"

GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
MODEL_DIR="${MODEL_DIR:-$PKG_DIR/model-$([ "${VISION:-0}" = 1 ] && echo vision || echo text)}"
LISTEN_PORT="${LISTEN_PORT:-1234}"
GLIBC_MIN=2.35
DRIVER_MIN=525
# KiB: MISTRALRS_V100_PLE_MAP=1 page-locks 12 GiB of the embedding table per rank; 15.7 GiB failed on one box, 31 GiB works
PLE_MEMLOCK_KIB=32505856
# 1536 x 1536: the largest picture measured with headroom at the vision KV default
VISION_MAX_PIXELS_TESTED=2359296
fails=0

ok() { printf '[ OK ] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*"; fails=$((fails + 1)); }

FAMILY=generic
ARCH=""
if [ -f "$MODEL_DIR/config.json" ] || [ -n "$(gguf_models "$MODEL_DIR")" ]; then
  ARCH="$(model_arch "$MODEL_DIR")"
  FAMILY="$(model_family "$MODEL_DIR")"
fi

if [ "$(uname -m)" = x86_64 ]; then ok "cpu architecture x86_64"; else fail "cpu architecture $(uname -m), x86_64 only"; fi

missing=""
for flag in avx2 fma bmi1 bmi2 f16c movbe abm; do grep -q -w "$flag" /proc/cpuinfo || missing="$missing $flag"; done
if [ -z "$missing" ]; then ok "cpu flags avx2 fma bmi1 bmi2 f16c movbe abm"; else fail "cpu lacks:$missing (needs Haswell / Zen or newer)"; fi

glibc="$(ldd --version 2>&1 | head -1 | grep -o '[0-9][0-9]*\.[0-9][0-9]*$')"
if [ -n "$glibc" ] && [ "$(printf '%s\n%s\n' "$GLIBC_MIN" "$glibc" | sort -V | head -1)" = "$GLIBC_MIN" ]; then
  ok "glibc $glibc"
else
  fail "glibc ${glibc:-unknown}, $GLIBC_MIN or newer needed (Ubuntu 22.04+); older systems: run it in a container, see README.md"
fi

if [ ! -x "$BIN" ]; then
  fail "$BIN is missing or not executable"
else
  unresolved="$(ldd "$BIN" 2>&1 | grep 'not found' | grep -v 'weak version' || true)"
  if [ -z "$unresolved" ]; then
    ok "all shared libraries resolve"
  else
    fail "shared libraries missing (extract the cuda12-libs package next to this script, or install CUDA 12 runtime + NCCL 2.27):"
    printf '%s\n' "$unresolved" | sed 's/^/        /'
  fi
fi

if ! command -v nvidia-smi > /dev/null 2>&1; then
  fail "nvidia-smi not found, the NVIDIA driver is not installed"
else
  driver="$(nvidia-smi --id="$GPUS" --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -1)"
  if [ -n "$driver" ] && [ "${driver%%.*}" -ge "$DRIVER_MIN" ] 2> /dev/null; then
    ok "driver $driver"
  else
    fail "driver ${driver:-unknown}, $DRIVER_MIN or newer needed"
  fi
  count=0
  first=""
  IFS=, read -ra ids <<< "$GPUS"
  # GPUS are nvidia-smi (PCI bus) indices; env.sh sets CUDA_DEVICE_ORDER=PCI_BUS_ID so the server sees the same cards
  for id in "${ids[@]}"; do
    if ! row="$(nvidia-smi -i "$id" --query-gpu=name,compute_cap,memory.total,memory.used --format=csv,noheader,nounits 2> /dev/null)"; then
      fail "GPU $id not found"
      continue
    fi
    name="$(printf '%s' "$row" | cut -d, -f1 | sed 's/^ *//; s/ *$//')"
    cc="$(printf '%s' "$row" | cut -d, -f2 | tr -d ' ')"
    total="$(printf '%s' "$row" | cut -d, -f3 | tr -d ' ')"
    used="$(printf '%s' "$row" | cut -d, -f4 | tr -d ' ')"
    [ "$cc" = 7.0 ] || fail "GPU $id is $name (compute capability $cc), this build has V100 (7.0) kernels only"
    [ -n "$first" ] || first="$name"
    [ "$name" = "$first" ] || warn "GPU $id is $name while GPU ${ids[0]} is $first: tensor parallelism runs at the slowest card"
    if [ "$total" -lt 30000 ]; then fail "GPU $id has $total MiB, the 32 GB card is needed"; fi
    if [ "$used" -gt 1000 ]; then fail "GPU $id already uses $used MiB (another process?), free it first"; fi
    count=$((count + 1))
  done
  if [ "$FAMILY" = swift ]; then
    if [ "$count" -eq 4 ] || [ "$count" -eq 8 ]; then ok "$count GPUs selected ($GPUS)"; else fail "GPUS=$GPUS selects $count GPUs, Swift needs 4 or 8"; fi
  elif [ "$FAMILY" = qwen4-moe ]; then
    if [ "$count" -eq 2 ] || [ "$count" -eq 4 ] || [ "$count" -eq 8 ]; then ok "$count GPUs selected ($GPUS)"; else fail "GPUS=$GPUS selects $count GPUs, Qwen4-35B-A3B needs 2, 4, or 8"; fi
  elif [ "$count" -ge 1 ]; then
    if [ "$count" -eq 4 ]; then ok "4 GPUs selected ($GPUS)"; else warn "$count GPU(s) selected ($GPUS), only 4 GPUs have been tried with other models"; fi
  else
    fail "GPUS=$GPUS selects no GPU"
  fi
fi

mem_gb=$(($(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024))
if [ "$FAMILY" = swift ]; then
  if [ "$mem_gb" -ge 128 ]; then
    ok "host memory ${mem_gb} GB"
  elif [ "$mem_gb" -ge 64 ]; then
    warn "host memory ${mem_gb} GB: the 47 GB embedding table is page-locked, tested only on 250 GB"
  else
    fail "host memory ${mem_gb} GB, 64 GB at least"
  fi
elif [ "$FAMILY" = gguf-moe ]; then
  if [ "$mem_gb" -ge 128 ]; then
    ok "host memory ${mem_gb} GB"
  elif [ "$mem_gb" -ge 96 ]; then
    warn "host memory ${mem_gb} GB: the 84 GB of weights are read through the page cache and each rank pins its embedding pages, tested only on 250 GB"
  else
    fail "host memory ${mem_gb} GB, 96 GB at least for the 84 GB Flash-Next GGUF"
  fi
elif [ "$FAMILY" = qwen4-moe ]; then
  if [ "$mem_gb" -ge 64 ]; then
    ok "host memory ${mem_gb} GB"
  elif [ "$mem_gb" -ge 32 ]; then
    warn "host memory ${mem_gb} GB: 64 GB or more recommended when PLE stays in host RAM"
  else
    fail "host memory ${mem_gb} GB, 32 GB at least"
  fi
else
  ok "host memory ${mem_gb} GB"
fi

if [ "$FAMILY" = swift ] && [ "${MISTRALRS_V100_PLE_MAP:-1}" = 1 ]; then
  # the limit of this shell; a systemd unit or a container has its own (LimitMEMLOCK=infinity, docker --ulimit memlock=-1)
  lock="$(ulimit -l)"
  if [ "$lock" = unlimited ] || [ "$lock" -ge "$PLE_MEMLOCK_KIB" ] 2> /dev/null; then
    ok "locked memory limit (ulimit -l) $lock"
  else
    fail "locked memory limit (ulimit -l) is $((lock / 1048576)) GiB, each rank pins 12 GiB of the embedding table plus its CUDA buffers (15.7 GiB failed on one machine, 31 GiB works): run 'ulimit -l unlimited' as root first, or start with MISTRALRS_V100_PLE_MAP=0 (copies the table instead, see README 4.3)"
  fi
fi

if [ "$FAMILY" = gguf-moe ] && [ "${MISTRALRS_V100_PLE_MAP:-1}" = 1 ]; then
  # the GGUF embedding table is page-locked per rank; one start with a 31.3 GiB limit still failed to register it
  lock="$(ulimit -l)"
  if [ "$lock" = unlimited ] || [ "$lock" -ge 67108864 ] 2> /dev/null; then
    ok "locked memory limit (ulimit -l) $lock"
  else
    fail "locked memory limit (ulimit -l) is $((lock / 1048576)) GiB: run 'ulimit -l unlimited' as root first (docker: --ulimit memlock=-1), or start with MISTRALRS_V100_PLE_MAP=0"
  fi
fi

if is_gguf_family "$FAMILY"; then
  models="$(gguf_models "$MODEL_DIR")"
  projectors="$(gguf_projectors "$MODEL_DIR")"
  broken="$(find -L "$MODEL_DIR" -maxdepth 1 -type l 2> /dev/null | wc -l)"
  if [ "$broken" -ne 0 ]; then
    fail "model dir $MODEL_DIR has $broken broken symlinks"
  fi
  have="$(grep -c . <<< "$models" || true)"
  case "$FAMILY" in
    gguf-dense)
      if [ -n "$projectors" ]; then
        ok "vision projector $(basename "$(head -1 <<< "$projectors")")"
      else
        fail "no mmproj*.gguf in $MODEL_DIR: Qwen3.8-27B loads only with its vision projector"
      fi
      for f in config.json tokenizer.json preprocessor_config.json; do
        [ -f "$MODEL_DIR/$f" ] || fail "$MODEL_DIR/$f is missing: the original model's config files must sit next to the GGUF files (README 11.2)"
      done
      ok "model dir $MODEL_DIR (Qwen3.8-27B GGUF dense, vision on, $have weight file(s))"
      ;;
    gguf-moe)
      declared="$(head -1 <<< "$models" | grep -o -e '-of-[0-9]*' | grep -o '[0-9]*' || true)"
      if [ -n "$declared" ] && [ "$((10#$declared))" -ne "$have" ]; then
        fail "model dir $MODEL_DIR has $have GGUF shard(s) and the file name says $((10#$declared))"
      else
        ok "model dir $MODEL_DIR (Qwen3.8-Flash-Next GGUF, text only, $have shard(s))"
      fi
      ;;
    *) warn "GGUF architecture of $MODEL_DIR has not been tested with this build (README 11.1)" ;;
  esac
elif [ -f "$MODEL_DIR/config.json" ]; then
  broken="$(find -L "$MODEL_DIR" -maxdepth 1 -type l 2> /dev/null | wc -l)"
  weights="$(find "$MODEL_DIR" -maxdepth 1 -name '*.safetensors' 2> /dev/null | wc -l)"
  if [ "$FAMILY" = swift ]; then
    files=0
    missing=0
    if [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
      while IFS= read -r f; do
        files=$((files + 1))
        [ -e "$MODEL_DIR/$f" ] || missing=$((missing + 1))
      done < <(index_files "$MODEL_DIR")
    fi
    ple="$(index_ple_shards "$MODEL_DIR" 2> /dev/null || echo 0)"
    if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
      fail "no model.safetensors.index.json in $MODEL_DIR, run prepare-model.sh"
    elif [ "$files" -eq 0 ] || [ "$missing" -ne 0 ] || [ "$ple" -eq 0 ]; then
      fail "model dir $MODEL_DIR: the index names $files weight files, $missing of them missing, and $ple embedding shards"
    elif model_has_vision "$MODEL_DIR" && ! grep -q '"model\.visual\.' "$MODEL_DIR/model.safetensors.index.json"; then
      fail "$MODEL_DIR/config.json has vision_config but the index has no vision tower; run prepare-model.sh (VISION=0 for text only)"
    elif model_has_vision "$MODEL_DIR"; then
      max_pixels="$(grep -o '"max_pixels" *: *[0-9]*' "$MODEL_DIR/preprocessor_config.json" 2> /dev/null | grep -o '[0-9]*$' || true)"
      if [ -z "$max_pixels" ] || [ "$max_pixels" -gt "$VISION_MAX_PIXELS_TESTED" ]; then
        warn "model dir $MODEL_DIR (Swift, vision on): no picture size cap (max_pixels ${max_pixels:-unset}); run VISION=1 prepare-model.sh, a big photo can run a GPU out of memory"
      else
        ok "model dir $MODEL_DIR (Swift, vision on, at most $max_pixels pixels per picture, $files weight files)"
      fi
    else
      ok "model dir $MODEL_DIR (Swift, text only, $files weight files)"
    fi
  elif [ "$FAMILY" = qwen4-moe ]; then
    files=0
    missing=0
    if [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
      while IFS= read -r f; do
        files=$((files + 1))
        [ -e "$MODEL_DIR/$f" ] || missing=$((missing + 1))
      done < <(index_files "$MODEL_DIR")
    fi
    if [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
      if [ "$files" -eq 0 ] || [ "$missing" -ne 0 ]; then
        fail "model dir $MODEL_DIR: the index names $files weight files, $missing of them missing"
      else
        ok "model dir $MODEL_DIR (Qwen4-35B-A3B, $files weight files)"
      fi
    elif [ "$weights" -eq 0 ]; then
      fail "model dir $MODEL_DIR has no *.safetensors"
    else
      ok "model dir $MODEL_DIR (Qwen4-35B-A3B, $weights weight file(s))"
    fi
  elif [ "$weights" -eq 0 ]; then
    fail "model dir $MODEL_DIR has no *.safetensors (only safetensors directories are supported)"
  elif [ "$broken" -ne 0 ]; then
    fail "model dir $MODEL_DIR has $broken broken symlinks"
  else
    case " $VALIDATED_ARCHS " in
      *" $ARCH "*) ok "model dir $MODEL_DIR (architecture $ARCH)" ;;
      *) warn "model dir $MODEL_DIR: architecture ${ARCH:-unknown} has not been tested with this build, see README.md 1.2" ;;
    esac
  fi
else
  fail "no config.json and no *.gguf in $MODEL_DIR: set MODEL_DIR, or run ./prepare-model.sh SRC_DIR first"
fi

if command -v ss > /dev/null 2>&1 && ss -ltn "sport = :$LISTEN_PORT" 2> /dev/null | grep -q LISTEN; then
  warn "port $LISTEN_PORT is already in use"
fi

if [ "$fails" -eq 0 ]; then echo "ready to start"; else echo "$fails problem(s) found"; fi
[ "$fails" -eq 0 ]
