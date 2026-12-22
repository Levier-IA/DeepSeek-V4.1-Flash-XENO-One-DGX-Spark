#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) on a single DGX Spark (TP=1, this machine only) with upstream TensorFold:
#   - Rank 0 (this Spark): tensorfold-dsv41 serve /model ... (OpenAI/Anthropic API on PORT)
# Usage: ./start.sh [restart] [extra tensorfold-dsv41 serve args]
#   DRY_RUN=1 ./start.sh       # print docker command without starting anything
#   FOREGROUND=1 ./start.sh    # stay attached to rank 0 logs (for systemd)
#   PREPARE=0 ./start.sh       # skip automatic scripts/prepare-tp1.sh check
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TP=1
source ./scripts/config.sh
source ./scripts/nodes.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
for v in CONTEXT POOL_TOKENS PARALLEL MAX_TOKENS; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, not ${!v}"
done
(( CONTEXT <= 1048576 )) || die "CONTEXT is at most 1048576, not $CONTEXT"
(( PARALLEL <= 16 )) || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh|max)$ ]] || die "REASONING_EFFORT must be low, medium, high, xhigh or max"

# Rank 0 command
SERVE=(tensorfold-dsv41 serve /model --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
       --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ "$THINKING" != 0 ]] || SERVE+=(--no-thinking)
[[ "$DRAFTS" != 0 ]] || SERVE+=(--no-drafts)
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
[[ "$API_KEY" != 1 ]] || SERVE+=(--api-key-file "$API_KEY_IN_CONTAINER")
SERVE+=("$@")

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  TensorFold (ashhart/TensorFold @ %s) · %s%s\n' "$M" "${TF_REF:0:8}" "$SERVED_NAME" "$R"
printf '%s  %s · 1 x DGX Spark (TP=1) · %s slots · %s ctx / %s pool · EXL3 mul1 · port %s%s\n\n' \
  "$D" "$MODEL_NAME" "$PARALLEL" "$CONTEXT" "$POOL_TOKENS" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another start script is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing docker commands; nothing is stopped, started or prepared"

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"
running_here() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
exists_here()  { docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }

stop_local() {
  if exists_here; then
    log "Stopping existing local container $CONTAINER_NAME"
    docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null 2>&1 || true
    save_log "$LOG_DIR" 0 "$CONTAINER_NAME" "$LOG_KEEP" >/dev/null 2>&1 || true
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  docker rm -f "${VISION_CONTAINER:-dsv41-vision}" >/dev/null 2>&1 || true
  "$PWD/scripts/memguard.sh" stop "$STATE_DIR/memguard.pid" 2>/dev/null || true
}

await_local_memory() {
  local waited=0
  while :; do
    HERE_GB=$(mem_available_gib)
    awk -v a="$HERE_GB" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a >= m)}' && return 0
    (( waited < MIN_AVAIL_WAIT_S )) || return 1
    sleep 2
    waited=$((waited + 2))
  done
}

if (( ! DRY )) && [[ "$MODE" == start ]] && running_here; then
  state=$(prepared_state) || die "cannot compute prepared_state"
  [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || \
    die "requested configuration differs from running server; run ./start.sh restart"
  log "$CONTAINER_NAME is already running on this Spark (port $PORT). Use ./start.sh restart or ./stop.sh."
  exit 0
fi

# ---------------------------------------------------------------- 1. setup
step 1 "Setup (TP=1): image, mul1 weights, packed Engram shards, and Triton AOT assets"
need_prepare=0
case "${PREPARE:-auto}" in
  1) need_prepare=1 ;;
  0) ;;
  *) state=$(prepared_state) || die "cannot compute prepared_state"
     [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || need_prepare=1 ;;
esac
if (( need_prepare )); then
  if (( DRY )); then
    log "DRY_RUN: scripts/prepare-tp1.sh would run now"
    if [[ ! -s "$MODEL_DIR/model.safetensors.index.json" && "${AUTO_DOWNLOAD:-1}" == 1 ]]; then
      log "DRY_RUN: would auto-download $MODEL_REPO -> $MODEL_DIR"
    fi
  else
    if running_here; then
      log "Stopping running server before preparation"
      stop_local
    fi
    ./scripts/prepare-tp1.sh
  fi
else
  log "Ready: $IMAGE, $MODEL_NAME, packed TP=1 Engram shards, and assets"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || (( DRY )) || die "image $IMAGE missing"

# ---------------------------------------------------------------- 2. checks
step 2 "Checks: previous server, port, memory (local only)"
if (( ! DRY )); then
  if exists_here; then stop_local; fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
  if (( MIN_AVAIL_GIB > 0 )); then
    await_local_memory || true
    here_gb=$HERE_GB
    if awk -v a="$here_gb" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $here_gb GiB memory available here, $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
  fi
  memguard_start
fi

# ---------------------------------------------------------------- 3. launch
foreground() {
  local code
  trap 'stop_local; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  code=$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)
  exit "$code"
}

VISION_BIND="${VISION_HOST:-127.0.0.1}"
if [[ "${VISION_NATIVE:-0}" != 1 || -n "${VISION_ADDR:-}" ]]; then
  VISION_ADDR="${VISION_ADDR:-$VISION_BIND:$VISION_PORT}"
fi

dsv41_engine_env ENGINE_ENV
ENGINE_ENV+=("TF_TP_DEVICE=0")

RUN_ARGS="--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK"
[[ -z "$LOG_MAX_SIZE" ]] || RUN_ARGS+=" --log-driver json-file --log-opt max-size=$LOG_MAX_SIZE --log-opt max-file=$LOG_MAX_FILE"

SECCOMP_LOCAL="$PWD/scripts/seccomp-io-uring.json"
SECCOMP_ARG_LOCAL=""
if [[ "${SECCOMP_IO_URING:-1}" == 1 && -s "$SECCOMP_LOCAL" ]]; then
  SECCOMP_ARG_LOCAL="--security-opt seccomp=$SECCOMP_LOCAL"
fi

AUTH=()
if [[ "$API_KEY" == 1 ]]; then
  if (( DRY )); then log "DRY_RUN: API_KEY=1 would read $API_KEY_FILE"
  else api_key_ensure; AUTH=(-H "@$(api_header_file)"); fi
fi

ATTIC_ENABLED=0
case "${ATTIC:-auto}" in
  1)
    if (( ! DRY )) && { [[ ! -S "$ATTIC_SOCKET" || ! -e "$ATTIC_KEY_FILE" ]]; }; then
      die "ATTIC=1 requires $ATTIC_SOCKET and $ATTIC_KEY_FILE (install/start spark-attic on this Spark)"
    fi
    ATTIC_ENABLED=1 ;;
  0) ATTIC_ENABLED=0 ;;
  auto)
    if [[ -S "$ATTIC_SOCKET" && -e "$ATTIC_KEY_FILE" ]]; then ATTIC_ENABLED=1; fi ;;
  *) die "ATTIC must be auto, 0, or 1 (got: $ATTIC)" ;;
esac

step 3 "Launch: container $CONTAINER_NAME (TP=1, this Spark only)"

if [[ "${VISION:-0}" == 1 ]]; then
  if [[ "${VISION_NATIVE:-0}" == 1 && -z "${VISION_ADDR:-}" ]]; then
    if (( DRY )); then
      log "[dry-run] vision: native embedded streaming BF16 CUDA (0 MiB idle, no sidecar container)"
    else
      docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      log "Vision: native embedded streaming BF16 CUDA encoder (0 MiB idle, no sidecar container)"
    fi
  elif (( DRY )); then
    log "[dry-run] vision sidecar $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS)"
  else
    docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
    log "Vision sidecar: $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows)"
    _vis_script="/vision/vision_encoder.py"
    [[ "${VISION_PROXY:-0}" != 1 ]] || _vis_script="/vision/vision_proxy.py"
    docker run -d --name "$VISION_CONTAINER" --init --gpus all --network host --memory=6g \
      -e "VISION_PRELOAD=${VISION_PRELOAD:-0}" \
      -e "VISION_STREAM=${VISION_STREAM:-1}" \
      -e "VISION_CACHE_MIB=${VISION_CACHE_MIB:-128}" \
      -e "VISION_RECOVER_TRUNCATED_JPEG=${VISION_RECOVER_TRUNCATED_JPEG:-1}" \
      -e "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.6" \
      -e "MALLOC_ARENA_MAX=2" \
      -e "MALLOC_MMAP_THRESHOLD_=131072" \
      -e "MALLOC_TRIM_THRESHOLD_=131072" \
      -v "$MODEL_DIR:/model:ro" \
      -v "$PWD/tools/vision:/vision:ro" \
      --entrypoint python3 \
      "$IMAGE" "$_vis_script" \
        --model /model --host "$VISION_BIND" --port "$VISION_PORT" \
        --max-images "$VISION_MAX_IMAGES" --max-rows "$VISION_MAX_ROWS" \
        --idle-unload-s "${VISION_IDLE_UNLOAD_S:-60}" >/dev/null
    for _ in $(seq 1 "$VISION_WAIT"); do
      ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN && break
      sleep 1
    done
    ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN || die "vision sidecar failed to listen on $VISION_BIND:$VISION_PORT (check: docker logs $VISION_CONTAINER)"
  fi
fi

here=(docker run -d --name "$CONTAINER_NAME" $RUN_ARGS $SECCOMP_ARG_LOCAL
      -v "$MODEL_DIR:/model:ro"
      -v "$HEAD_ENGRAM_DIR:/engram:ro"
      -v "$ASSETS_DIR:/assets:ro"
      -v "$PREPARED_DIR:/prepared"
      -v "$SESSIONS_DIR:/sessions"
      -v "$RUNTIME_CACHE_DIR:/cache")
if [[ "$API_KEY" == 1 ]]; then here+=(-v "$API_KEY_FILE:$API_KEY_IN_CONTAINER:ro"); fi
if (( ATTIC_ENABLED )); then
  log "Display carveout (spark-attic): enabled (${ATTIC_MIB} MiB via $ATTIC_SOCKET)"
  here+=(-v "$(dirname "$ATTIC_SOCKET"):$(dirname "$ATTIC_SOCKET")"
         -v "$ATTIC_KEY_FILE:$ATTIC_KEY_FILE:ro"
         -e "TF_CUDA_CARVEOUT=1"
         -e "TF_CUDA_CARVEOUT_SOURCE=daemon"
         -e "TF_CUDA_CARVEOUT_SOCKET=$ATTIC_SOCKET"
         -e "TF_CUDA_CARVEOUT_KEY_FILE=$ATTIC_KEY_FILE"
         -e "TF_CUDA_CARVEOUT_MIB=$ATTIC_MIB")
fi
for x in "${ENGINE_ENV[@]}" "TF_TP_RANK=0"; do here+=(-e "$x"); done
here+=("$IMAGE" "${SERVE[@]}")

if (( DRY )); then
  printf '[dry-run] rank 0 here (TP=1):\n  %s\n' "$(printf '%q ' "${here[@]}")"
  exit 0
fi
log "Rank 0 here (TP=1): ${SERVE[*]}"
"${here[@]}" >/dev/null
[[ "${FOREGROUND:-0}" != 1 ]] || foreground

# ---------------------------------------------------------------- 4. load
step 4 "Loading: EXL3 mul1 weights, Engram tables, and KV pool (TP=1)"
docker logs -f "$CONTAINER_NAME" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  die "$1"
}
start=$SECONDS
until curl -sf --max-time 5 "${AUTH[@]}" "$URL/v1/models" >/dev/null 2>&1; do
  running_here || fail "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  sleep 5
done
kill $LOGS_PID 2>/dev/null || true
log "Server answered after $((SECONDS - start))s"

# ---------------------------------------------------------------- 5. smoke test
step 5 "Smoke test: one chat completion"
if smoke=$(curl -s --max-time 300 "${AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 16, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Reply with the number only.\"}]}" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

if awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}'; then
  mem_here=$(mem_available_gib)
  log "Memory after load: ${mem_here} GiB available here (memguard floor: $MEMGUARD_GIB GiB)"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! (TP=1) on port %s%s\n\n' "$G" "$SERVED_NAME" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED_NAME)
    Engine   ashhart/TensorFold @ ${TF_REF:0:12} (dsv41-serve, TP=1)
    Weights  $MODEL_DIR (EXL3 mul1)
    Window   $CONTEXT tokens · $PARALLEL slots · pool $POOL_TOKENS · drafts $( [[ "$DRAFTS" == 1 ]] && echo on || echo off) · vision $( [[ "$VISION" == 1 ]] && { [[ "${VISION_NATIVE:-0}" == 1 && -z "${VISION_ADDR:-}" ]] && echo native || echo sidecar; } || echo off)
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
