#!/usr/bin/env bash
# glm5-serve.sh: the single entry of the GLM-5.3-Flash NVFP4 server on eight V100s (TOPOLOGY=pp2|tp8).
#   run [serve flags]     foreground: start the server, wait until a request is answered, then supervise all ranks
#   start [serve flags]   the same, detached; returns 0 once the server is ready
#   stop                  stop the server of LOG_DIR with every rank (DRAIN_S > 0 first waits for requests in flight)
#   status [--deep]       0 healthy, 1 not running, 2 still starting, 3 running but not answering (--deep sends a request)
#   cmd [serve flags]     print the environment and stage command(s), start nothing
# Knobs are env vars; KEY=VALUE lines of GLM5_SERVE_ENV (default glm5-serve.env next to this file, none = no file) fill
# unset ones (pre-existing shell/CLI env vars win; later lines in the file overwrite earlier lines):
#   BIN MODEL_DIR (required)   LISTEN_HOST=127.0.0.1 LISTEN_PORT=8196   TOPOLOGY=pp2|tp8   SERVED_MODEL_NAME=
#   GPUS_STAGE0=0,1,2,3 GPUS_STAGE1=4,5,6,7 BOUNDARY=23   GPUS_TP8=0,1,2,3,4,5,6,7
#   GLM5_NEXT=<--glm5-next spec>   MAX_MODEL_LEN=262400 MAX_SEQS=8 PREFIX_CACHE_N=0   CHAT_TEMPLATE=auto|none|FILE
#   LOG_DIR=<here>/logs LOG_KEEP=5   STARTUP_TIMEOUT=1800 (0 = no limit) PROBE=1 PROBE_TIMEOUT=300 START_WAIT=1
#   STOP_GRACE=20 DRAIN_S=0   LOCK_DIR=<dir of gpuN lock files> LOCK_WAIT=0   GPU_IDLE_MIB=500 (0 = no check)
#   CPU_LIST= NICE= LIB_DIRS=   THP=off|keep (off: no transparent huge pages, or the load stalls in compaction)
#   RUST_LOG=   EXTRA_ARGS=
# The serve flags -p --host -m --max-model-len --max-seqs --prefix-cache-n -j --glm5-next override their knobs; any other
# flag goes to `mistralrs serve` as it is. Exit code of run: 0 after a requested stop, 2 bad setup, 3 busy, 4 never ready,
# else the code of the stage that ended first (70 = one rank failed and the whole group stopped).
set -uo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SELF=$HERE/$(basename "$0")
NAME=glm5-serve
EXIT_SETUP=2
EXIT_BUSY=3
EXIT_NOT_READY=4
EXIT_UNHEALTHY=3
HEALTH_POLL_S=2
HEALTH_CURL_S=2
STATUS_PROBE_S=120
EXIT_WAIT_S=120
STOP_EXTRA_S=10
STAGES=2
RANKS_PER_STAGE=4
PROBE_BODY='{"model":"default","prompt":"Hello","max_tokens":4,"temperature":0}'
SESSION=
GROUP=
RC=$EXIT_NOT_READY
STAGE_PID=()
PASS=()

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() {
    local code=$1
    shift
    echo "$NAME: $*" >&2
    exit "$code"
}

load_env_file() {
    local file=${GLM5_SERVE_ENV:-$HERE/$NAME.env} line key
    [ "$file" != none ] && [ -f "$file" ] || return 0
    local -A pre_set=()
    while IFS= read -r key; do
        pre_set[$key]=1
    done < <(compgen -e)
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%$'\r'}
        case "$line" in '' | \#*) continue ;; esac
        key=${line%%=*}
        [[ "$line" == *=* && "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "$EXIT_SETUP" "$file: not a KEY=VALUE line: $line"
        # Pre-existing CLI/shell env vars win; later lines in the file overwrite earlier ones.
        [ -n "${pre_set[$key]+x}" ] || export "$key=${line#*=}"
    done < "$file"
}

apply_topology() {
    if [ "$TOPOLOGY" = tp8 ]; then
        STAGES=1
        RANKS_PER_STAGE=8
    else
        STAGES=2
        RANKS_PER_STAGE=4
    fi
}

defaults() {
    BIN=${BIN:-}
    MODEL_DIR=${MODEL_DIR:-}
    LISTEN_HOST=${LISTEN_HOST:-127.0.0.1}
    LISTEN_PORT=${LISTEN_PORT:-8196}
    SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-}
    TOPOLOGY=${TOPOLOGY:-pp2}
    BOUNDARY=${BOUNDARY:-23}
    GLM5_NEXT=${GLM5_NEXT:-}
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-262400}
    MAX_SEQS=${MAX_SEQS:-8}
    PREFIX_CACHE_N=${PREFIX_CACHE_N:-0}
    CHAT_TEMPLATE=${CHAT_TEMPLATE:-auto}
    LOG_DIR=${LOG_DIR:-$HERE/logs}
    LOG_KEEP=${LOG_KEEP:-5}
    STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-1800}
    PROBE=${PROBE:-1}
    PROBE_TIMEOUT=${PROBE_TIMEOUT:-300}
    START_WAIT=${START_WAIT:-1}
    STOP_GRACE=${STOP_GRACE:-20}
    DRAIN_S=${DRAIN_S:-0}
    LOCK_DIR=${LOCK_DIR:-}
    LOCK_WAIT=${LOCK_WAIT:-0}
    GPU_IDLE_MIB=${GPU_IDLE_MIB:-500}
    CPU_LIST=${CPU_LIST:-}
    NICE=${NICE:-}
    LIB_DIRS=${LIB_DIRS:-}
    THP=${THP:-off}
    EXTRA_ARGS=${EXTRA_ARGS:-}
    apply_topology
    local visible=${CUDA_VISIBLE_DEVICES:-}
    if [ "$TOPOLOGY" = tp8 ]; then
        if [ -z "${GPUS_TP8:-}" ] && [ "$(awk -F, '{print NF}' <<< "$visible")" = "$RANKS_PER_STAGE" ]; then
            GPUS_TP8=$visible
        fi
    else
        # A caller that names all eight cards in one list (the test harness) means: first four stage 0, last four stage 1.
        if [ -z "${GPUS_STAGE0:-}${GPUS_STAGE1:-}" ] && [ "$(awk -F, '{print NF}' <<< "$visible")" = $((STAGES * RANKS_PER_STAGE)) ]; then
            GPUS_STAGE0=$(cut -d, -f1-"$RANKS_PER_STAGE" <<< "$visible")
            GPUS_STAGE1=$(cut -d, -f$((RANKS_PER_STAGE + 1))- <<< "$visible")
        fi
    fi
    GPUS_STAGE0=${GPUS_STAGE0:-0,1,2,3}
    GPUS_STAGE1=${GPUS_STAGE1:-4,5,6,7}
    GPUS_TP8=${GPUS_TP8:-0,1,2,3,4,5,6,7}
}

parse_serve_flags() {
    local arg
    PASS=()
    while [ $# -gt 0 ]; do
        arg=$1
        case "$arg" in
        --port=* | --host=* | --model-id=* | --served-model-name=* | --model-name=* | --max-model-len=* | --max-seqs=* | --prefix-cache-n=* | --chat-template=* | --glm5-next=*)
            shift
            set -- "${arg%%=*}" "${arg#*=}" "$@"
            continue
            ;;
        esac
        case "$arg" in
        -p | --port | --host | -m | --model-id | --served-model-name | --model-name | --max-model-len | --max-seqs | --prefix-cache-n | -j | --chat-template | --glm5-next)
            [ $# -ge 2 ] || die "$EXIT_SETUP" "$arg needs a value"
            case "$arg" in
            -p | --port) LISTEN_PORT=$2 ;;
            --host) LISTEN_HOST=$2 ;;
            -m | --model-id) MODEL_DIR=$2 ;;
            --served-model-name | --model-name) SERVED_MODEL_NAME=$2 ;;
            --max-model-len) MAX_MODEL_LEN=$2 ;;
            --max-seqs) MAX_SEQS=$2 ;;
            --prefix-cache-n) PREFIX_CACHE_N=$2 ;;
            -j | --chat-template) CHAT_TEMPLATE=$2 ;;
            --glm5-next) GLM5_NEXT=$2 ;;
            esac
            shift 2
            ;;
        *)
            PASS+=("$arg")
            shift
            ;;
        esac
    done
}

derive() {
    STATE=$LOG_DIR/$NAME.state
    LAST=$LOG_DIR/$NAME.last
    local host=$LISTEN_HOST
    [ "$host" != 0.0.0.0 ] || host=127.0.0.1
    URL=http://$host:$LISTEN_PORT
}

number() { [[ "$2" =~ ^[0-9]+$ ]] || die "$EXIT_SETUP" "$1 must be a number, got '$2'"; }

validate() {
    [ -n "$BIN" ] || die "$EXIT_SETUP" "BIN is not set (the mistralrs binary)"
    [ -x "$BIN" ] || die "$EXIT_SETUP" "$BIN is missing or not executable"
    [ -n "$MODEL_DIR" ] || die "$EXIT_SETUP" "MODEL_DIR is not set (-m)"
    [ -f "$MODEL_DIR/config.json" ] || die "$EXIT_SETUP" "no config.json in $MODEL_DIR"
    case "$TOPOLOGY" in
    pp2 | tp8) apply_topology ;;
    *) die "$EXIT_SETUP" "TOPOLOGY must be pp2 or tp8, got '$TOPOLOGY'" ;;
    esac
    if [ "$TOPOLOGY" = pp2 ]; then
        case "${GLM5_HIERARCHICAL_TP8:-}" in
        1 | [Oo][Nn] | [Tt][Rr][Uu][Ee] | [Yy][Ee][Ss] | [Aa][Uu][Tt][Oo])
            echo "$NAME: WARNING: TOPOLOGY=pp2 conflicts with GLM5_HIERARCHICAL_TP8=${GLM5_HIERARCHICAL_TP8}; set GLM5_HIERARCHICAL_TP8=0 for PP2" >&2
            ;;
        esac
    fi
    number LISTEN_PORT "$LISTEN_PORT"
    [ "$TOPOLOGY" = tp8 ] || number BOUNDARY "$BOUNDARY"
    number MAX_MODEL_LEN "$MAX_MODEL_LEN"
    number MAX_SEQS "$MAX_SEQS"
    number STARTUP_TIMEOUT "$STARTUP_TIMEOUT"
    number STOP_GRACE "$STOP_GRACE"
    number GPU_IDLE_MIB "$GPU_IDLE_MIB"
    number LOCK_WAIT "$LOCK_WAIT"
    command -v curl > /dev/null || die "$EXIT_SETUP" "curl is needed for the health checks"
    case "$THP" in
    off) command -v python3 > /dev/null || die "$EXIT_SETUP" "python3 is needed to turn huge pages off (THP=keep skips it)" ;;
    keep) ;;
    *) die "$EXIT_SETUP" "THP must be off or keep, got '$THP'" ;;
    esac
    local distinct
    if [ "$TOPOLOGY" = tp8 ]; then
        ALL_GPUS=$(tr ',' '\n' <<< "$GPUS_TP8" | sort -n | paste -sd, -)
        distinct=$(tr ',' '\n' <<< "$ALL_GPUS" | grep -cE '^[0-9]+$')
        [ "$distinct" = "$RANKS_PER_STAGE" ] && [ "$(tr ',' '\n' <<< "$ALL_GPUS" | sort -u | wc -l)" = "$distinct" ] \
            || die "$EXIT_SETUP" "GPUS_TP8=$GPUS_TP8 must name $RANKS_PER_STAGE distinct cards"
    else
        ALL_GPUS=$(tr ',' '\n' <<< "$GPUS_STAGE0,$GPUS_STAGE1" | sort -n | paste -sd, -)
        distinct=$(tr ',' '\n' <<< "$ALL_GPUS" | grep -cE '^[0-9]+$')
        [ "$distinct" = $((STAGES * RANKS_PER_STAGE)) ] && [ "$(tr ',' '\n' <<< "$ALL_GPUS" | sort -u | wc -l)" = "$distinct" ] \
            || die "$EXIT_SETUP" "GPUS_STAGE0=$GPUS_STAGE0 and GPUS_STAGE1=$GPUS_STAGE1 must name $RANKS_PER_STAGE distinct cards each"
    fi
    case "$CHAT_TEMPLATE" in
    auto)
        command -v python3 > /dev/null || die "$EXIT_SETUP" "python3 is needed to rewrite the chat template (or set CHAT_TEMPLATE)"
        [ -f "$MODEL_DIR/chat_template.jinja" ] || die "$EXIT_SETUP" "no chat_template.jinja in $MODEL_DIR (CHAT_TEMPLATE=none skips it)"
        ;;
    none) ;;
    *) [ -f "$CHAT_TEMPLATE" ] || die "$EXIT_SETUP" "chat template $CHAT_TEMPLATE does not exist" ;;
    esac
}

state_get() { [ -f "$STATE" ] && sed -n "s/^$1=//p" "$STATE" | head -n 1; }

write_state() {
    printf '%s\n' "pid=$$" "phase=$1" "session=$SESSION" "group=$GROUP" "topology=$TOPOLOGY" "host=$LISTEN_HOST" \
        "port=$LISTEN_PORT" "started=$STARTED" "stage0=${STAGE_PID[0]:-}" "stage1=${STAGE_PID[1]:-}" "bin=$BIN" \
        "model=$MODEL_DIR" > "$STATE.tmp" && mv -f "$STATE.tmp" "$STATE"
}

launcher_pid() {
    local pid
    pid=$(state_get pid) || return 1
    [ -n "$pid" ] && [ "$pid" != "$$" ] && [ -r "/proc/$pid/cmdline" ] || return 1
    tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "$NAME\.sh" && echo "$pid"
}

use_recorded_run() {
    SESSION=$(state_get session) || return 0
    GROUP=$(state_get group)
    BIN=$(state_get bin)
    LISTEN_HOST=$(state_get host)
    LISTEN_PORT=$(state_get port)
    local rec_topo
    rec_topo=$(state_get topology)
    [ -z "$rec_topo" ] || TOPOLOGY=$rec_topo
    apply_topology
    derive
}

http_code() {
    local code
    code=$(curl -s -o /dev/null -m "$2" -w '%{http_code}' "$URL$1" 2> /dev/null)
    echo "${code:-000}"
}

probe_request() {
    exec curl -s -o "$LOG_DIR/probe.json" -m "$1" -w '%{http_code}' -H 'Content-Type: application/json' -d "$PROBE_BODY" \
        "$URL/v1/completions" > "$LOG_DIR/probe.code" 2> /dev/null
}

probe_passed() { [ "$(cat "$LOG_DIR/probe.code" 2> /dev/null)" = 200 ] && grep -q '"completion_tokens"' "$LOG_DIR/probe.json"; }

probe() {
    (probe_request "$1")
    probe_passed
}

# Engine processes of this deployment: every rank carries `@SESSION` in PP2 or `GLM5_SERVE_SESSION` in its environment.
members() {
    [ -n "$SESSION" ] || return 0
    {
        ps -ww -eo pid=,pgid=,args= | awk -v me="$$" -v g="$GROUP" -v s="$SESSION" -v bin="$BIN" '
            BEGIN { needle = "@" s }
            $1 == me { next }
            index($0, needle " ") || substr($0, length($0) - length(needle) + 1) == needle || (g != "" && $2 == g && $3 == bin) { print $1 }'
        grep -Flzx "GLM5_SERVE_SESSION=$SESSION" /proc/[0-9]*/environ 2> /dev/null \
            | awk -F/ -v me="$$" '$3 != me { print $3 }'
    } | sort -u
}

existing() {
    local pid
    for pid in "$@"; do
        [ ! -d "/proc/$pid" ] || echo "$pid"
    done
}

# A rank that got its signal keeps its card until the driver has torn its context down, with an empty command line by
# then: wait for the pids themselves, not for the command lines.
stop_members() {
    local pids left t
    pids=$(members)
    [ -n "$pids" ] || return 0
    # shellcheck disable=SC2086
    kill -TERM $pids 2> /dev/null
    for ((t = 0; t < STOP_GRACE * 2; t++)); do
        # shellcheck disable=SC2086
        left=$(existing $pids)
        [ -n "$left" ] || return 0
        sleep 0.5
    done
    log "not gone $STOP_GRACE s after TERM, sending KILL: $(tr '\n' ' ' <<< "$left")"
    # shellcheck disable=SC2086
    kill -KILL $left 2> /dev/null
    for ((t = 0; t < EXIT_WAIT_S * 2; t++)); do
        # shellcheck disable=SC2086
        left=$(existing $pids)
        [ -n "$left" ] || return 0
        sleep 0.5
    done
    return 1
}

rotate_logs() {
    local stamp old
    compgen -G "$LOG_DIR/stage?.log" > /dev/null || [ -e "$LOG_DIR/launcher.log" ] || return 0
    stamp=$(date +%Y%m%d-%H%M%S)
    old=$LOG_DIR/old/$stamp
    mkdir -p "$old"
    mv -f "$LOG_DIR"/stage?.log "$LOG_DIR"/workers-? "$LOG_DIR"/launcher.log "$LOG_DIR"/probe.json "$old"/ 2> /dev/null
    # shellcheck disable=SC2012
    ls -1d "$LOG_DIR"/old/[0-9]*-[0-9]* 2> /dev/null | sort | head -n -"$LOG_KEEP" | while IFS= read -r stale; do
        rm -rf -- "$stale"
    done
}

take_locks() {
    [ -n "$LOCK_DIR" ] || return 0
    command -v flock > /dev/null || die "$EXIT_SETUP" "flock is needed for LOCK_DIR"
    local gpu fd wait_args=(-n)
    [ "$LOCK_WAIT" = 0 ] || wait_args=(-w "$LOCK_WAIT")
    # Ascending order, the same files as the other jobs of the box, so two holders can never wait on each other.
    for gpu in $(tr ',' ' ' <<< "$ALL_GPUS"); do
        exec {fd}>> "$LOCK_DIR/gpu$gpu" || die "$EXIT_SETUP" "cannot open $LOCK_DIR/gpu$gpu"
        flock "${wait_args[@]}" "$fd" || die "$EXIT_BUSY" "GPU $gpu is held by another job ($LOCK_DIR/gpu$gpu)"
    done
}

check_idle() {
    [ "$GPU_IDLE_MIB" != 0 ] || return 0
    local busy
    busy=$(nvidia-smi --id="$ALL_GPUS" --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', *' -v lim="$GPU_IDLE_MIB" '$2 + 0 > lim { printf "%s (%s MiB) ", $1, $2 }') \
        || die "$EXIT_SETUP" "nvidia-smi failed (GPU_IDLE_MIB=0 skips the idle check)"
    [ -z "$busy" ] || die "$EXIT_BUSY" "GPUs are not idle: $busy"
}

make_template() {
    TEMPLATE_ARGS=()
    case "$CHAT_TEMPLATE" in
    none) ;;
    auto)
        # The engine's minijinja has neither `x.0.y` nor `{% break %}`; the checkpoint's template is rewritten, not edited.
        python3 -I "$HERE/glm_chat_template.py" "$MODEL_DIR/chat_template.jinja" "$LOG_DIR/chat_template.glm.jinja" \
            || die "$EXIT_SETUP" "the chat template of $MODEL_DIR could not be rewritten"
        TEMPLATE_ARGS=(-j "$LOG_DIR/chat_template.glm.jinja")
        ;;
    *) TEMPLATE_ARGS=(-j "$CHAT_TEMPLATE") ;;
    esac
}

stage_command() {
    local stage=$1 gpus=$2 libs=${LD_LIBRARY_PATH:-} push_ar=1
    [ -z "$LIB_DIRS" ] || libs=$LIB_DIRS${libs:+:$libs}
    STAGE_ENV=(MISTRALRS_V100=1 "GLM5_SERVE_SESSION=$SESSION" "CUDA_MODULE_LOADING=${CUDA_MODULE_LOADING:-LAZY}"
        "MISTRALRS_NO_NCCL=${MISTRALRS_NO_NCCL:-0}" "MISTRALRS_V100_PUSH_ALLREDUCE=${MISTRALRS_V100_PUSH_ALLREDUCE:-$push_ar}"
        "MISTRALRS_CUDA_GRAPHS=${MISTRALRS_CUDA_GRAPHS:-0}" "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
        "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}" NO_COLOR=1
        "RUST_LOG=${RUST_LOG:-warn,mistralrs_core=info,mistralrs_cli=info}" "RUST_BACKTRACE=${RUST_BACKTRACE:-1}"
        "CUDA_VISIBLE_DEVICES=$gpus" "MISTRALRS_V100_WORKER_LOG_DIR=$LOG_DIR/workers-$stage")
    local htp8_mode=0
    case "${GLM5_HIERARCHICAL_TP8:-}" in
    1 | [Oo][Nn] | [Tt][Rr][Uu][Ee] | [Yy][Ee][Ss] | [Aa][Uu][Tt][Oo]) htp8_mode=1 ;;
    esac
    if [ "$TOPOLOGY" = tp8 ] || [ "$htp8_mode" = 1 ]; then
        STAGE_ENV+=(
            "GLM5_HIERARCHICAL_TP8=${GLM5_HIERARCHICAL_TP8:-1}"
            "MISTRALRS_V100_ISLAND_ALLREDUCE=${MISTRALRS_V100_ISLAND_ALLREDUCE:-1}"
            "MISTRALRS_V100_ISLAND_AR_COMPRESS=${MISTRALRS_V100_ISLAND_AR_COMPRESS:-1}"
            "GLM5_MLA_DCP2=${GLM5_MLA_DCP2:-0}"
            "GLM5_COMM_OVERLAP=${GLM5_COMM_OVERLAP:-1}"
            "GLM5_DENSE_W8=${GLM5_DENSE_W8:-all}"
            "GLM5_MHC_FUSED_ZC_PROXY=${GLM5_MHC_FUSED_ZC_PROXY:-0}"
            "MISTRALRS_V100_P2P_RS_AG=${MISTRALRS_V100_P2P_RS_AG:-1}"
            "MISTRALRS_V100_P2P_RS_HC_COMBINE=${MISTRALRS_V100_P2P_RS_HC_COMBINE:-0}"
        )
    fi
    # Cap P2P at NVLink so cross-socket TP8 never probes peer PCIe BAR1 MMIO under strict VT-d IOMMU.
    [ "$TOPOLOGY" != tp8 ] || STAGE_ENV+=(
        "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}"
        "NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}"
    )
    [ -z "$libs" ] || STAGE_ENV+=("LD_LIBRARY_PATH=$libs")
    STAGE_CMD=()
    [ "$THP" != off ] || STAGE_CMD+=(python3 -I "$HERE/glm_no_thp.py")
    [ -z "$NICE" ] || STAGE_CMD+=(nice -n "$NICE")
    [ -z "$CPU_LIST" ] || STAGE_CMD+=(taskset -c "$CPU_LIST")
    if [ "$TOPOLOGY" = tp8 ]; then
        STAGE_CMD+=("$BIN")
    else
        STAGE_CMD+=("$BIN" --pipeline-stage "$stage/$STAGES:$BOUNDARY@$SESSION")
    fi
    [ -z "$GLM5_NEXT" ] || STAGE_CMD+=(--glm5-next "$GLM5_NEXT")
    local served_args=()
    [ -z "$SERVED_MODEL_NAME" ] || served_args=(--served-model-name "$SERVED_MODEL_NAME")
    # shellcheck disable=SC2206
    STAGE_CMD+=(serve --host "$LISTEN_HOST" -p "$LISTEN_PORT" -m "$MODEL_DIR" "${served_args[@]}" --max-model-len "$MAX_MODEL_LEN"
        --max-seqs "$MAX_SEQS" --prefix-cache-n "$PREFIX_CACHE_N" "${TEMPLATE_ARGS[@]}" $EXTRA_ARGS "${PASS[@]}")
}

start_stage() {
    stage_command "$1" "$2"
    mkdir -p "$LOG_DIR/workers-$1"
    env "${STAGE_ENV[@]}" "${STAGE_CMD[@]}" > "$LOG_DIR/stage$1.log" 2>&1 < /dev/null &
    STAGE_PID[$1]=$!
    log "stage $1 on GPUs $2: pid ${STAGE_PID[$1]}, log $LOG_DIR/stage$1.log"
}

stage_ended() {
    RC=$2
    [ "$RC" != 0 ] || RC=1
    local why=
    [ "$2" != 70 ] || why=" (one rank failed and the group stopped)"
    log "stage $1 ended first with code $2$why; stopping every rank"
    grep -hE "ERROR|panicked|fail-stop" "$LOG_DIR"/stage?.log "$LOG_DIR"/workers-?/* 2> /dev/null | tail -n 5
}

dead_stage() {
    local stage
    for stage in "${!STAGE_PID[@]}"; do
        kill -0 "${STAGE_PID[$stage]}" 2> /dev/null && continue
        wait "${STAGE_PID[$stage]}"
        stage_ended "$stage" $?
        return 0
    done
    return 1
}

wait_ready() {
    local begin=$SECONDS health_s probe_pid
    while :; do
        if [ "$stopping" = 1 ]; then
            log "stop requested during the start"
            RC=0
            return 1
        fi
        dead_stage && return 1
        [ "$(http_code /health "$HEALTH_CURL_S")" != 200 ] || break
        if [ "$STARTUP_TIMEOUT" != 0 ] && [ $((SECONDS - begin)) -ge "$STARTUP_TIMEOUT" ]; then
            log "no answer on /health $STARTUP_TIMEOUT s after the start (STARTUP_TIMEOUT); see $LOG_DIR/stage?.log"
            RC=$EXIT_NOT_READY
            return 1
        fi
        sleep "$HEALTH_POLL_S"
    done
    health_s=$((SECONDS - begin))
    if [ "$PROBE" = 1 ]; then
        (probe_request "$PROBE_TIMEOUT") &
        probe_pid=$!
        wait "$probe_pid"
        if [ "$stopping" = 1 ]; then
            kill "$probe_pid" 2> /dev/null
            log "stop requested during the start"
            RC=0
            return 1
        fi
        dead_stage && return 1
        if ! probe_passed; then
            log "/health answers but the first request failed: $(head -c 300 "$LOG_DIR/probe.json" 2> /dev/null)"
            RC=$EXIT_NOT_READY
            return 1
        fi
    fi
    log "READY after $((SECONDS - begin)) s (/health after $health_s s): $(members | wc -l) processes, $URL"
    grep -h "KV pool" "$LOG_DIR/stage0.log" 2> /dev/null | head -n 1
    return 0
}

supervise() {
    local done_pid code stage
    while [ "$stopping" = 0 ]; do
        dead_stage && return
        done_pid=
        wait -n -p done_pid "${STAGE_PID[@]}"
        code=$?
        [ -n "${done_pid:-}" ] || continue
        stage=0
        [ -z "${STAGE_PID[1]:-}" ] || [ "$done_pid" != "${STAGE_PID[1]}" ] || stage=1
        stage_ended "$stage" "$code"
        return
    done
    log "stop requested"
    RC=0
}

finish() {
    trap - EXIT
    trap '' TERM INT HUP
    write_state stopping
    stop_members || log "ranks of session $SESSION are still exiting $EXIT_WAIT_S s after KILL; their cards are not free yet"
    rm -f /dev/shm/mistralrs_pp."$SESSION".*
    {
        cat "$STATE"
        echo "ended=$(date +%s)"
        echo "rc=$RC"
    } > "$LAST" 2> /dev/null
    rm -f "$STATE"
    log "stopped, exit code $RC"
    exit "$RC"
}

refuse_if_running() {
    local pid
    pid=$(launcher_pid) && die "$EXIT_BUSY" "already running from $LOG_DIR (launcher pid $pid); stop it first"
    [ "$(http_code /health "$HEALTH_CURL_S")" != 200 ] || die "$EXIT_BUSY" "something already answers $URL/health"
}

cmd_run() {
    validate
    mkdir -p "$LOG_DIR" || die "$EXIT_SETUP" "cannot create $LOG_DIR"
    refuse_if_running
    [ -n "${GLM5_SERVE_ROTATED:-}" ] || rotate_logs
    take_locks
    check_idle
    make_template
    SESSION=glm$(date +%s)p$$
    STARTED=$(date +%s)
    [ "$(ps -o pgid= -p $$ | tr -d ' ')" != "$$" ] || GROUP=$$
    stopping=0
    trap 'stopping=1' TERM INT HUP
    trap finish EXIT
    write_state starting
    log "session $SESSION: topology $TOPOLOGY, model $MODEL_DIR, options '${GLM5_NEXT:-engine defaults}', max length $MAX_MODEL_LEN, $MAX_SEQS sequences"
    if [ "$TOPOLOGY" = tp8 ]; then
        start_stage 0 "$GPUS_TP8"
    else
        start_stage 1 "$GPUS_STAGE1"
        start_stage 0 "$GPUS_STAGE0"
    fi
    write_state starting
    if wait_ready; then
        write_state ready
        supervise
    fi
    exit "$RC"
}

cmd_start() {
    validate
    mkdir -p "$LOG_DIR" || die "$EXIT_SETUP" "cannot create $LOG_DIR"
    refuse_if_running
    rotate_logs
    local pid begin
    begin=$(date +%s)
    GLM5_SERVE_ROTATED=1 setsid bash "$SELF" run "$@" > "$LOG_DIR/launcher.log" 2>&1 < /dev/null &
    pid=$!
    echo "starting: launcher pid $pid, log $LOG_DIR/launcher.log"
    [ "$START_WAIT" = 1 ] || return 0
    while kill -0 "$pid" 2> /dev/null; do
        if [ "$(state_get phase)" = ready ] && [ "$(state_get started)" -ge "$begin" ]; then
            tail -n 2 "$LOG_DIR/launcher.log"
            return 0
        fi
        sleep "$HEALTH_POLL_S"
    done
    wait "$pid"
    local code=$?
    echo "the launcher exited with code $code before the server was ready:"
    tail -n 15 "$LOG_DIR/launcher.log"
    [ "$code" != 0 ] || code=$EXIT_NOT_READY
    return "$code"
}

in_flight() {
    local text
    text=$(curl -s -f -m "$HEALTH_CURL_S" "$URL/metrics" 2> /dev/null) || return 1
    awk '/^http_requests_in_flight/ { n += $NF } END { print n + 0 }' <<< "$text"
}

drain() {
    [ "$DRAIN_S" -gt 0 ] || return 0
    local t busy
    for ((t = 0; t < DRAIN_S; t++)); do
        busy=$(in_flight) || {
            echo "no /metrics, cannot wait for the requests in flight"
            return 0
        }
        [ "$busy" != 0 ] || return 0
        sleep 1
    done
    echo "$busy requests still in flight after $DRAIN_S s (DRAIN_S), stopping anyway"
}

cmd_stop() {
    local pid t left
    number DRAIN_S "$DRAIN_S"
    number STOP_GRACE "$STOP_GRACE"
    use_recorded_run
    pid=$(launcher_pid) || true
    if [ -z "$pid" ]; then
        if [ -z "$SESSION" ]; then
            echo "not running (LOG_DIR $LOG_DIR)"
            return 0
        fi
        left=$(members)
        [ -z "$left" ] || echo "the launcher is gone, stopping its $(wc -l <<< "$left") engine processes"
        stop_members
        rm -f /dev/shm/mistralrs_pp."$SESSION".*
        mv -f "$STATE" "$LAST"
    else
        drain
        kill -TERM "$pid" 2> /dev/null
        for ((t = 0; t < (STOP_GRACE + EXIT_WAIT_S + STOP_EXTRA_S) * 2; t++)); do
            [ -d "/proc/$pid" ] || break
            sleep 0.5
        done
        if [ -d "/proc/$pid" ]; then
            echo "the launcher (pid $pid) did not exit, killing it and its engine processes"
            kill -KILL "$pid" 2> /dev/null
            stop_members
            rm -f /dev/shm/mistralrs_pp."$SESSION".*
            mv -f "$STATE" "$LAST"
        fi
    fi
    left=$(members)
    if [ -n "$left" ]; then
        echo "still alive: $(tr '\n' ' ' <<< "$left")"
        return 1
    fi
    echo "stopped"
}

cmd_status() {
    local deep=0 pid phase started count health begin
    [ "${1:-}" != --deep ] || deep=1
    use_recorded_run
    pid=$(launcher_pid) || true
    count=$(members | wc -l)
    if [ -z "$pid" ]; then
        if [ "$count" != 0 ]; then
            echo "the launcher is gone but $count engine processes of session $SESSION still run; '$NAME.sh stop' removes them"
            return "$EXIT_UNHEALTHY"
        fi
        echo "not running (LOG_DIR $LOG_DIR)"
        [ ! -f "$LAST" ] || echo "last run: session $(sed -n 's/^session=//p' "$LAST"), exit code $(sed -n 's/^rc=//p' "$LAST"), ended $(date -d "@$(sed -n 's/^ended=//p' "$LAST")" '+%F %T' 2> /dev/null)"
        return 1
    fi
    phase=$(state_get phase)
    started=$(state_get started)
    echo "$phase: launcher pid $pid, session $SESSION, up $(($(date +%s) - started)) s, $count of $((STAGES * RANKS_PER_STAGE)) engine processes, $URL"
    grep -h "KV pool" "$LOG_DIR/stage0.log" 2> /dev/null | head -n 1
    ! command -v nvidia-smi > /dev/null || echo "GPU memory used (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' | tr ',' ':' | paste -sd' ' -)"
    [ "$phase" = ready ] || return 2
    health=$(http_code /health "$HEALTH_CURL_S")
    echo "/health: $health"
    [ "$health" = 200 ] && [ "$count" = $((STAGES * RANKS_PER_STAGE)) ] || return "$EXIT_UNHEALTHY"
    [ "$deep" = 1 ] || return 0
    begin=$(date +%s.%N)
    if probe "$STATUS_PROBE_S"; then
        echo "request: answered in $(awk -v a="$begin" -v b="$(date +%s.%N)" 'BEGIN { printf "%.2f", b - a }') s"
        return 0
    fi
    echo "request: failed ($(head -c 200 "$LOG_DIR/probe.json" 2> /dev/null))"
    return "$EXIT_UNHEALTHY"
}

cmd_print() {
    validate
    make_template_dry
    SESSION=SESSION
    local stage gpus word stages=(1 0)
    [ "$TOPOLOGY" != tp8 ] || stages=(0)
    for stage in "${stages[@]}"; do
        if [ "$TOPOLOGY" = tp8 ]; then
            gpus=$GPUS_TP8
        else
            gpus=$GPUS_STAGE0
            [ "$stage" = 0 ] || gpus=$GPUS_STAGE1
        fi
        stage_command "$stage" "$gpus"
        printf 'stage %s: env' "$stage"
        for word in "${STAGE_ENV[@]}" "${STAGE_CMD[@]}"; do
            [[ "$word" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]] || word=${word@Q}
            printf ' %s' "$word"
        done
        echo
    done
}

make_template_dry() {
    TEMPLATE_ARGS=()
    case "$CHAT_TEMPLATE" in
    none) ;;
    auto) TEMPLATE_ARGS=(-j "$LOG_DIR/chat_template.glm.jinja") ;;
    *) TEMPLATE_ARGS=(-j "$CHAT_TEMPLATE") ;;
    esac
}

ACTION=${1:-}
[ $# -eq 0 ] || shift
load_env_file
defaults
case "$ACTION" in
run | start | cmd)
    parse_serve_flags "$@"
    derive
    case "$ACTION" in
    run) cmd_run ;;
    start) cmd_start "$@" ;;
    cmd) cmd_print ;;
    esac
    ;;
stop)
    derive
    cmd_stop
    ;;
status)
    derive
    cmd_status "$@"
    ;;
*)
    sed -n '2,7p' "$SELF" | sed 's/^# \{0,1\}//'
    exit "$EXIT_SETUP"
    ;;
esac
