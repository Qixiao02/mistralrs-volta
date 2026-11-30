#!/usr/bin/env bash
# prepare-model.sh SRC_DIR [DST_DIR]: gets a model directory ready for start.sh.
# Swift-1.5-Qwen3.8-Flash-Next-NVFP4: builds the directory the server loads. DST_DIR gets a symlink to every file of SRC_DIR plus
#   VISION=0 (default): DST_DIR model-text, a config.json without vision_config (text only);
#   VISION=1: DST_DIR model-vision, config.json as is and a preprocessor_config.json whose max_pixels caps every picture at
#   MAX_PIXELS (default 1048576 = 1024 x 1024; the vision tower's memory grows with the picture area).
# GGUF (Qwen3.8-27B or Qwen3.8-Flash-Next GSQ-RCO IQ3_S, README 11): DST_DIR model-gguf gets a symlink to every .gguf file and, for the
#   27B model, to the original model's config files (BASE_DIR, default SRC_DIR/base); VERIFY=1 checks the sha256 of the files.
# Any other model needs no preparation: the script only checks the directory and tells how to start it.
# SRC_DIR is only read, never modified.
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/env.sh"

die() { echo "error: $*" >&2; exit 1; }

SRC="${1:-}"
[ -n "$SRC" ] || die "usage: [VISION=1] prepare-model.sh SRC_DIR [DST_DIR]"
[ -d "$SRC" ] || die "$SRC is not a directory"
SRC="$(cd "$SRC" && pwd)"
VISION="${VISION:-0}"
MAX_PIXELS="${MAX_PIXELS:-1048576}"
case "$VISION" in 0) DST="${2:-$PKG_DIR/model-text}" ;; 1) DST="${2:-$PKG_DIR/model-vision}" ;; *) die "VISION must be 0 or 1" ;; esac

# GGUF source: DST_DIR (default model-gguf) gets a symlink to every *.gguf of SRC_DIR and, for Qwen3.8-27B, the original model's config
# files (BASE_DIR, default SRC_DIR/base or SRC_DIR itself): config.json, tokenizer.json, preprocessor_config.json and the optional rest.
# VERIFY=1 also compares the sha256 of the files named in GGUF-SHA256SUMS (reads 12 GB for the 27B model, 84 GB for Flash-Next).
GGUF_BASE_REQUIRED="config.json tokenizer.json preprocessor_config.json"
GGUF_BASE_OPTIONAL="tokenizer_config.json video_preprocessor_config.json generation_config.json chat_template.jinja processor_config.json"

verify_gguf_sums() {
  local f want got sums="$PKG_DIR/GGUF-SHA256SUMS"
  [ -f "$sums" ] || { echo "note: no GGUF-SHA256SUMS next to this script, nothing to verify against"; return 0; }
  for f in "$@"; do
    want="$(awk -v n="$(basename "$f")" '$2 == n {print $1}' "$sums")"
    if [ -z "$want" ]; then echo "note: $(basename "$f") is not in GGUF-SHA256SUMS"; continue; fi
    got="$(sha256sum "$f" | cut -d' ' -f1)"
    [ "$got" = "$want" ] || die "sha256 of $f is $got, GGUF-SHA256SUMS says $want"
    echo "sha256 ok: $(basename "$f")"
  done
}

check_flash_projector() {
  command -v python3 > /dev/null 2>&1 || die "python3 is required to check a Flash projector"
  python3 - "$1" << 'PY'
import struct
import sys

FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
EXPECTED = {
    "general.type": "mmproj", "clip.projector_type": "qwen3vl_merger",
    "clip.vision.block_count": 27, "clip.vision.embedding_length": 1152,
    "clip.vision.projection_dim": 2560, "clip.vision.patch_size": 16,
    "clip.vision.spatial_merge_size": 2,
}

with open(sys.argv[1], "rb") as handle:
    def read(fmt):
        size = struct.calcsize(fmt)
        data = handle.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        return struct.unpack(fmt, data)[0]

    def string():
        size = read("<Q")
        if size > 1 << 20:
            raise ValueError("oversized GGUF metadata string")
        data = handle.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF metadata string")
        return data.decode("utf-8")

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            element, count = read("<I"), read("<Q")
            if count > 1 << 20:
                raise ValueError("oversized GGUF metadata array")
            return [value(element) for _ in range(count)]
        return read(FORMATS[kind])

    if handle.read(4) != b"GGUF" or read("<I") not in (2, 3):
        raise ValueError("not a supported GGUF projector")
    read("<Q")
    metadata = {}
    for _ in range(read("<Q")):
        key, kind = string(), read("<I")
        metadata[key] = value(kind)
    for key, expected in EXPECTED.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Flash projector requires {key}={expected}, got {metadata.get(key)!r}")
print("Flash projector header geometry is compatible; this is not a weight-identity check")
PY
}

prepare_gguf() {
  local src="$1" dst="$2" first family base f declared have projector="" linked=0
  local projector_name="mmproj-Swift-derived-Flash-Next-BF16.gguf"
  [ ! "$dst" -ef "$src" ] || die "GGUF destination must differ from the source directory"
  first="$(gguf_models "$src" | head -1)"
  case "$(gguf_arch "$first")" in
    qwen35) family=gguf-dense ;;
    qwen4exp) family=gguf-moe ;;
    *) family=gguf-other ;;
  esac
  [ "$(find -L "$src" -maxdepth 1 -type l | wc -l)" -eq 0 ] || die "$src has broken symlinks: $(find -L "$src" -maxdepth 1 -type l | head -3 | tr '\n' ' ')"
  mkdir -p "$dst"
  case "$family" in
    gguf-dense)
      [ -n "$(gguf_projectors "$src")" ] || die "no mmproj*.gguf in $src: Qwen3.8-27B loads only with its vision projector (mmproj-Qwen3.8-27B-BF16.gguf)"
      base="${BASE_DIR:-}"
      if [ -z "$base" ]; then
        if [ -f "$src/base/config.json" ]; then base="$src/base"; else base="$src"; fi
      fi
      for f in $GGUF_BASE_REQUIRED; do
        [ -f "$base/$f" ] || die "$base/$f is missing: copy the original Qwen/Qwen3.8-27B config files (README 11.2) to $src/base or set BASE_DIR"
      done
      for f in $GGUF_BASE_REQUIRED $GGUF_BASE_OPTIONAL; do
        [ ! -e "$base/$f" ] || ln -sfn "$(readlink -f "$base/$f")" "$dst/$f"
      done
      grep -q '"vision_config"' "$dst/config.json" || die "$base/config.json has no vision_config: it is not the Qwen3.8-27B config"
      ;;
    gguf-moe)
      declared="$(head -1 <<< "$(gguf_models "$src")" | grep -o -e '-of-[0-9]*' | grep -o '[0-9]*' || true)"
      have="$(gguf_models "$src" | grep -c . || true)"
      if [ -n "$declared" ] && [ "$((10#$declared))" -ne "$have" ]; then
        die "$src has $have GGUF shard(s) and the file name says $((10#$declared))"
      fi
      projector="${GGUF_MMPROJ:-}"
      if [ -n "$projector" ]; then
        [ "${GGUF_MMPROJ_PROVENANCE:-}" = swift-derived ] || die "set GGUF_MMPROJ_PROVENANCE=swift-derived; official projector identity is not established"
        [ -f "$projector" ] && [ -r "$projector" ] || die "GGUF_MMPROJ is not a readable file: $projector"
        projector="$(readlink -f "$projector")"
        if [ "$dst/$projector_name" -ef "$projector" ] && [ ! -L "$dst/$projector_name" ]; then
          die "projector destination would replace its source file"
        fi
        check_flash_projector "$projector" || die "incompatible Flash projector header"
        echo "projector provenance: swift-derived compatible combination, not an official Qwen projector claim"
        echo "projector checksum is unverified unless VERIFY=1 matches an entry in GGUF-SHA256SUMS"
      elif [ -n "$(gguf_projectors "$src")" ]; then
        echo "note: Flash projector not linked; set GGUF_MMPROJ and GGUF_MMPROJ_PROVENANCE explicitly"
      fi
      ;;
    *)
      echo "note: the architecture of $first has not been tested with this build, README 11.1 (start.sh needs ALLOW_UNTESTED_GGUF=1)"
      ;;
  esac
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    ln -sfn "$(readlink -f "$f")" "$dst/$(basename "$f")"
    linked=$((linked + 1))
  done < <(gguf_models "$src"; [ "$family" = gguf-moe ] || gguf_projectors "$src")
  if [ -n "$projector" ]; then
    ln -sfn "$projector" "$dst/$projector_name"
    linked=$((linked + 1))
    echo "projector mapping: $projector -> $dst/$projector_name"
  fi
  if [ "${VERIFY:-0}" = 1 ]; then
    while IFS= read -r f; do verify_gguf_sums "$f"; done < <(gguf_files "$dst")
  fi
  echo "model dir ready: $dst ($family, $linked GGUF file(s) linked)"
  echo "start with: MODEL_DIR=$dst ./start.sh"
}

if [ -n "$(gguf_models "$SRC")" ]; then
  prepare_gguf "$SRC" "${2:-$PKG_DIR/model-gguf}"
  exit 0
fi

[ -f "$SRC/config.json" ] || die "no config.json in $SRC"
count() { find "$SRC" -maxdepth 1 -name "$1" | wc -l; }
arch="$(model_arch "$SRC")"

if [ "$arch" != "$SWIFT_ARCH" ]; then
  [ "$(count '*.safetensors')" -gt 0 ] || die "no *.safetensors in $SRC (only safetensors model directories are supported)"
  [ "$(find -L "$SRC" -maxdepth 1 -type l | wc -l)" -eq 0 ] || die "$SRC has broken symlinks: $(find -L "$SRC" -maxdepth 1 -type l | head -3 | tr '\n' ' ')"
  echo "architecture ${arch:-unknown}: no preparation needed, the server reads the directory as it is"
  case " $VALIDATED_ARCHS " in
    *" $arch "*) ;;
    *) echo "note: this architecture has not been tested with this build, see README.md 1.2" ;;
  esac
  echo "start with: MODEL_DIR=$SRC ./start.sh"
  exit 0
fi

[ -f "$SRC/tokenizer.json" ] || die "no tokenizer.json in $SRC"
[ -f "$SRC/model.safetensors.index.json" ] || die "no model.safetensors.index.json in $SRC"
files=0
while IFS= read -r f; do
  [ -e "$SRC/$f" ] || die "$SRC/$f is named by model.safetensors.index.json but missing (a broken link? the 1Cat-vLLM directory links its embedding files to the Qwen3.8-Flash-Next-NVFP4-RadixArk directory next to it)"
  files=$((files + 1))
done < <(index_files "$SRC")
ple="$(index_ple_shards "$SRC")"
[ "$files" -gt 0 ] && [ "$ple" -gt 0 ] || die "model.safetensors.index.json in $SRC names $files weight files and $ple embedding shards"
if [ "$VISION" = 1 ]; then
  model_has_vision "$SRC" || die "VISION=1 but $SRC/config.json has no vision_config"
  grep -q '"model\.visual\.' "$SRC/model.safetensors.index.json" || die "VISION=1 but the index of $SRC has no vision tower tensors"
  [ -f "$SRC/preprocessor_config.json" ] || die "VISION=1 but $SRC has no preprocessor_config.json"
  [ "$MAX_PIXELS" -ge 65536 ] 2> /dev/null || die "MAX_PIXELS must be a pixel count of at least 65536, got $MAX_PIXELS"
fi
command -v python3 > /dev/null 2>&1 || command -v jq > /dev/null 2>&1 || die "python3 or jq is needed to write config.json"

mkdir -p "$DST"
find "$SRC" -mindepth 1 -maxdepth 1 ! -name '.*' -printf '%f\n' | while IFS= read -r name; do
  case "$name" in config.json | preprocessor_config.json) continue ;; esac
  ln -sfn "$(readlink -f "$SRC/$name")" "$DST/$name"
done

# rm first: a symlink left by an older run would write through to SRC
rm -f "$DST/config.json" "$DST/preprocessor_config.json"
if [ "$VISION" = 1 ]; then
  cp "$SRC/config.json" "$DST/config.json"
  if command -v python3 > /dev/null 2>&1; then
    python3 - "$SRC/preprocessor_config.json" "$DST/preprocessor_config.json" "$MAX_PIXELS" << 'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)
cfg["max_pixels"] = int(sys.argv[3])
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
  else
    jq --argjson px "$MAX_PIXELS" '.max_pixels = $px' "$SRC/preprocessor_config.json" > "$DST/preprocessor_config.json"
  fi
  echo "model dir ready: $DST (vision on, at most $MAX_PIXELS pixels per picture; $files weight files, $ple embedding shards)"
  echo "start with: MODEL_DIR=$DST ./start.sh"
  exit 0
fi

[ ! -e "$SRC/preprocessor_config.json" ] || ln -sfn "$(readlink -f "$SRC/preprocessor_config.json")" "$DST/preprocessor_config.json"
if command -v python3 > /dev/null 2>&1; then
  python3 - "$SRC/config.json" "$DST/config.json" << 'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)
cfg.pop("vision_config", None)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
else
  jq 'del(.vision_config)' "$SRC/config.json" > "$DST/config.json"
fi

echo "model dir ready: $DST (text only; $files weight files, $ple embedding shards)"
echo "start with: MODEL_DIR=$DST ./start.sh"
