# Shared by the scripts of this package: source it, do not run it.
PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${BIN:-$PKG_DIR/bin/mistralrs}"
if [ -d "$PKG_DIR/lib" ]; then
  export LD_LIBRARY_PATH="$PKG_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# GPUS are nvidia-smi indices; CUDA's default FASTEST_FIRST order differs on boxes with mixed cards
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
# the server exits with this code when one rank fails and takes the group down; start.sh restarts on it
GROUP_FAIL_STOP_EXIT=70

SWIFT_ARCH=Qwen4ExpForConditionalGeneration
QWEN4_MOE_ARCH=Qwen4MoeForConditionalGeneration
# architectures this build has loaded and answered with (README 1.2); Swift and Qwen4-35B-A3B are also tuned
VALIDATED_ARCHS="$SWIFT_ARCH $QWEN4_MOE_ARCH Qwen3_5MoeForConditionalGeneration Qwen3_5ForConditionalGeneration"

# architectures[0] of DIR/config.json, empty when it cannot be read
model_arch() {
  local cfg="$1/config.json"
  local arch=""
  [ -f "$cfg" ] || return 0
  if command -v python3 > /dev/null 2>&1; then
    arch="$(python3 -c 'import json, sys; print((json.load(open(sys.argv[1], encoding="utf-8")).get("architectures") or [""])[0])' "$cfg" 2> /dev/null || true)"
  fi
  if [ -z "$arch" ]; then
    arch="$(tr -d '\r\n' < "$cfg" | grep -o '"architectures" *: *\[[^]]*\]' | grep -o '"[A-Za-z0-9_]*"' | sed -n 2p | tr -d '"' || true)"
  fi
  printf '%s\n' "$arch"
}

# GGUF files of DIR, one path per line (symlinks followed): the model shards and the vision projector(s)
gguf_files() {
  find -L "$1" -maxdepth 1 -type f -name '*.gguf' 2> /dev/null | sort
}

gguf_projectors() {
  gguf_files "$1" | grep -i '/mmproj[^/]*$' || true
}

gguf_models() {
  gguf_files "$1" | grep -v -i '/mmproj[^/]*$' || true
}

# One string metadata value, empty when the file or the key cannot be read.
gguf_string() {
  python3 -c '
import struct
import sys

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def string(f):
    return f.read(read(f, "<Q")[0])


def skip(f, kind):
    if kind in SCALARS:
        f.read(struct.calcsize(SCALARS[kind]))
    elif kind == 8:
        string(f)
    elif kind == 9:
        element = read(f, "<I")[0]
        for _ in range(read(f, "<Q")[0]):
            skip(f, element)


with open(sys.argv[1], "rb") as f:
    if f.read(4) == b"GGUF":
        read(f, "<I")
        read(f, "<Q")
        for _ in range(read(f, "<Q")[0]):
            key = string(f)
            kind = read(f, "<I")[0]
            if key == sys.argv[2].encode() and kind == 8:
                print(string(f).decode())
                break
            skip(f, kind)
' "$1" "$2" 2> /dev/null || true
}

# general.architecture of one GGUF file, empty when it cannot be read; without python3 the file name decides
gguf_arch() {
  local arch=""
  if command -v python3 > /dev/null 2>&1; then
    arch="$(gguf_string "$1" general.architecture)"
  else
    case "$(basename "$1")" in
      *Flash-Next*) arch=qwen4exp ;;
      *27B*) arch=qwen35 ;;
    esac
  fi
  echo "$arch"
}

# gguf-dense = Qwen3.8-27B GSQ-RCO (qwen35, needs its vision projector), gguf-moe = Qwen3.8-Flash-Next GSQ-RCO (qwen4exp),
# gguf-other = any other GGUF (not tested), swift = Swift-1.5-Qwen3.8-Flash-Next, qwen4-moe = Qwen4-35B-A3B (FP8/NVFP4),
# generic = any other safetensors model
model_family() {
  local first
  first="$(gguf_models "$1" | head -1)"
  if [ -n "$first" ]; then
    case "$(gguf_arch "$first")" in
      qwen35) echo gguf-dense ;;
      qwen4exp) echo gguf-moe ;;
      *) echo gguf-other ;;
    esac
  elif [ "$(model_arch "$1")" = "$SWIFT_ARCH" ]; then
    echo swift
  elif [ "$(model_arch "$1")" = "$QWEN4_MOE_ARCH" ]; then
    echo qwen4-moe
  else
    echo generic
  fi
}

is_gguf_family() {
  case "$1" in gguf-*) return 0 ;; *) return 1 ;; esac
}

# config.json decides whether the server loads the vision tower
model_has_vision() {
  grep -q '"vision_config"' "$1/config.json"
}

# weight files named by DIR/model.safetensors.index.json; the engine reads the index, not file name patterns
index_files() {
  { grep -o '"[^"]*\.safetensors"' "$1/model.safetensors.index.json" || true; } | tr -d '"' | sort -u
}

# Swift's FP8 embedding table shards named by the index
index_ple_shards() {
  { grep -o 'ngram_embedding\.shard_[0-9]*\.weight"' "$1/model.safetensors.index.json" || true; } | sort -u | wc -l
}
