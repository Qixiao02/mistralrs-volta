#!/usr/bin/env bash
# Stops the server and its tensor-parallel workers started from this package.
. "$(dirname "$(readlink -f "$0")")/env.sh"

# start.sh's restart loop goes first, or it would start the server again
LOG_DIR="${LOG_DIR:-$PKG_DIR/logs}"
supervisor="$(cat "$LOG_DIR/supervisor.pid" 2> /dev/null || true)"
if [ -n "$supervisor" ] && tr '\0' ' ' < "/proc/$supervisor/cmdline" 2> /dev/null | grep -q 'start\.sh'; then
  kill -TERM "$supervisor" 2> /dev/null || true
fi

list="$(ps -eo pid,args | awk -v b="$BIN" -v me="$$" 'index($0, b " serve") && $1 != me { print $1 }')"
[ -n "$list" ] || { echo "no server running from $BIN"; exit 0; }

alive() {
  local p
  for p in $list; do kill -0 "$p" 2> /dev/null && return 0; done
  return 1
}

# shellcheck disable=SC2086
kill -TERM $list 2> /dev/null
for _ in $(seq 1 30); do
  alive || { echo "stopped"; exit 0; }
  sleep 1
done
# shellcheck disable=SC2086
kill -KILL $list 2> /dev/null
sleep 1
alive && { echo "some processes are still alive: $list"; exit 1; }
echo "stopped (killed)"
