#!/usr/bin/env bash
# Sends one short chat request to the running server, prints the answer and the decode speed. Exit code 1 when it fails.
# For the Qwen3.8-27B GGUF model (MODEL_DIR with its vision projector) it also sends one picture and checks the answer names the colors;
# SMOKE_IMAGE=0 skips that, SMOKE_IMAGE=1 forces it for any model that takes pictures.
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/env.sh"

HOST="${LISTEN_HOST:-127.0.0.1}"
[ "$HOST" != 0.0.0.0 ] || HOST=127.0.0.1
BASE="http://$HOST:${LISTEN_PORT:-1234}"
# thinking would spend the whole token budget of such a short request on reasoning_content
BODY='{"model":"default","messages":[{"role":"user","content":"What is 17 times 3? Answer with the number only."}],"max_tokens":128,"temperature":0,"enable_thinking":false}'

curl -fsS --max-time 5 "$BASE/health" > /dev/null || { echo "server is not ready at $BASE"; exit 1; }
start="$(date +%s.%N)"
resp="$(curl -fsS --max-time 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$BODY")"
end="$(date +%s.%N)"

if command -v python3 > /dev/null 2>&1; then
  printf '%s' "$resp" | python3 -c '
import json
import sys

wall = float(sys.argv[1])
data = json.load(sys.stdin)
text = data["choices"][0]["message"].get("content") or ""
usage = data.get("usage", {})
done = usage.get("completion_tokens", 0)
print("answer:", text.strip()[:200])
print("prompt tokens %s, completion tokens %s, wall %.2f s" % (usage.get("prompt_tokens"), done, wall))
sys.exit(0 if done > 0 else 1)
' "$(awk -v a="$start" -v b="$end" 'BEGIN { printf "%.3f", b - a }')"
else
  printf '%s\n' "$resp"
fi

image="${SMOKE_IMAGE:-auto}"
if [ "$image" = auto ]; then
  image=0
  if [ -n "${MODEL_DIR:-}" ] && [ -d "$MODEL_DIR" ] && [ "$(model_family "$MODEL_DIR")" = gguf-dense ]; then image=1; fi
fi
if [ "$image" = 1 ]; then
  command -v python3 > /dev/null 2>&1 || { echo "the picture check needs python3"; exit 1; }
  python3 - "$BASE" << 'PY'
import base64
import json
import struct
import sys
import urllib.request
import zlib

SIZE = 448


def png(pixel):
    rows = bytearray()
    for y in range(SIZE):
        rows.append(0)
        for x in range(SIZE):
            rows.extend(pixel(x, y))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


def pixel(x, y):
    if (x - SIZE // 2) ** 2 + (y - SIZE // 2) ** 2 < (SIZE // 6) ** 2:
        return (255, 255, 255)
    return (220, 20, 20) if x < SIZE // 2 else (20, 20, 220)


url = "data:image/png;base64," + base64.b64encode(png(pixel)).decode()
body = json.dumps({"model": "default", "max_tokens": 160, "temperature": 0, "enable_thinking": False,
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": url}},
                       {"type": "text", "text": "Describe the colors and shapes in this image."}]}]}).encode()
request = urllib.request.Request(sys.argv[1] + "/v1/chat/completions", body, {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=300) as response:
    data = json.load(response)
text = (data["choices"][0]["message"].get("content") or "").lower()
print("picture answer:", text.strip()[:240].replace("\n", " "))
missing = [color for color in ("red", "blue", "white") if color not in text]
if missing:
    print("picture check failed: the answer does not mention", ", ".join(missing))
    sys.exit(1)
print("picture check passed (red, blue and white named)")
PY
fi
echo "smoke test passed"
