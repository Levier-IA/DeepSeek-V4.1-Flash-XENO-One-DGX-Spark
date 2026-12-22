#!/usr/bin/env bash
# Prepare a single DGX Spark (TP=1) to serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) with upstream TensorFold:
#   1. Preflight: local docker and GPU
#   2. Engine image (zig/Dockerfile) built locally
#   3. Local EXL3 (mul1) weights at MODEL_DIR verified (auto-downloaded from MODEL_REPO if missing/incomplete; set AUTO_DOWNLOAD=0 to disable)
#   4. External Engram shards (47 & 48 of deepseek-ai/DeepSeek-V4.1-Flash-1214) packed for world=1
#      (engram-l{1,14}-r0of1.bin in HEAD_ENGRAM_DIR), reusing local ENGRAM_SOURCE_DIR when present
#   5. Runtime assets (engram-token-map.bin, rope.bin, sigs.json, aot/ sm_121 Triton cubins for rank 0) generated
#   6. Prepared marker written
# Safe to re-run: every step skips work that is already done. Pass --rebuild to force Docker image rebuild.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export TP=1
source ./scripts/config.sh
source ./scripts/nodes.sh

REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

# ---------------------------------------------------------------- 1. preflight
mkdir -p "$STATE_DIR" "$CACHE_ROOT" "$HF_CACHE/hub" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
exec 9>"$STATE_DIR/prepare-tp1.lock"
flock -n 9 || die "another prepare-tp1.sh is already running; wait for it or stop it"

log "Preflight checks on this Spark (TP=1)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
nvidia-smi -L >/dev/null 2>&1 || warn "nvidia-smi failed on this node: is the NVIDIA driver working?"

# ---------------------------------------------------------------- 2. engine image
hash=$(image_hash)
built=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
if [[ $REBUILD -eq 1 || "$built" != "$hash" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { log "Pulling $BASE_IMAGE"; docker pull "$BASE_IMAGE" >/dev/null; }
  log "Building $IMAGE from $TF_REPO @ ${TF_REF:0:12} (Zig $ZIG_VERSION, sm_121)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  cp zig/Dockerfile "$ctx/Dockerfile"
  mkdir -p "$ctx/patches-upstream"
  cp -r zig/patches-upstream/. "$ctx/patches-upstream/" 2>/dev/null || true
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  docker build "${nocache[@]}" -t "$IMAGE" -f "$ctx/Dockerfile" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" \
    --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" \
    --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
    --build-arg IMAGE_HASH="$hash" \
    "$ctx"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built (hash $hash; --rebuild forces it)"
fi

# ---------------------------------------------------------------- 3. local weights (mul1 EXL3)
model_complete() {
  [[ -d "$MODEL_DIR" ]] || return 1
  local f
  for f in config.json tokenizer.json model.safetensors.index.json; do
    [[ -s "$MODEL_DIR/$f" ]] || return 1
  done
  python3 -c '
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set((idx.get("weight_map") or {}).values()))
assert shards, "empty weight_map"
missing = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
sys.exit(0 if not missing else 1)
' "$MODEL_DIR" 2>/dev/null
}

if ! model_complete; then
  if [[ "${AUTO_DOWNLOAD:-1}" == 1 ]]; then
    command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed: pip install -U huggingface_hub
  (Needed to download $MODEL_REPO into $MODEL_DIR; or download manually / set MODEL_DIR in scripts/local.sh.)"
    mkdir -p "$MODEL_DIR"
    log "Downloading EXL3 checkpoint $MODEL_REPO into $MODEL_DIR (~109 GiB; resumes)"
    hf download "$MODEL_REPO" --local-dir "$MODEL_DIR" \
      || die "failed to download $MODEL_REPO into $MODEL_DIR"
  else
    die "MODEL_DIR is missing or incomplete: $MODEL_DIR
  Download the EXL3 checkpoint first:
    hf download $MODEL_REPO --local-dir $MODEL_DIR
  Or leave AUTO_DOWNLOAD=1 (default) / point MODEL_DIR in scripts/local.sh to your existing checkpoint."
  fi
fi
for f in config.json tokenizer.json model.safetensors.index.json; do
  [[ -s "$MODEL_DIR/$f" ]] || die "MODEL_DIR $MODEL_DIR is missing $f"
done
model_complete || die "MODEL_DIR $MODEL_DIR is missing one or more safetensors shards listed in model.safetensors.index.json"
python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))
q = c.get("quantization_config") or {}
qm, cb = q.get("quant_method"), q.get("codebook")
assert qm == "exl3", f"expected exl3, got {qm}"
assert cb == "mul1", f"expected mul1 codebook, got {cb}"
ver, ab = q.get("version"), q.get("avg_bits", q.get("bits"))
print(f"Verified EXL3 mul1 checkpoint (version={ver}, bits={ab})")
' "$MODEL_DIR/config.json"

# ---------------------------------------------------------------- 4. external Engram shards (world=1)
have_r0=0
[[ -s "$HEAD_ENGRAM_DIR/engram-l1-r0of1.bin" && -s "$HEAD_ENGRAM_DIR/engram-l14-r0of1.bin" ]] && have_r0=1

if [[ $have_r0 -eq 0 ]]; then
  shards=($ENGRAM_SHARDS)
  use_local_engram=0
  if [[ -n "${ENGRAM_SOURCE_DIR:-}" && -d "$ENGRAM_SOURCE_DIR" ]]; then
    use_local_engram=1
    for f in model.safetensors.index.json config.json "${shards[@]}"; do
      if [[ ! -s "$ENGRAM_SOURCE_DIR/$f" ]]; then
        use_local_engram=0
        break
      fi
      if [[ -n "${ENGRAM_SHARD_SIZE[$f]:-}" ]]; then
        actual=$(stat -L -c %s "$ENGRAM_SOURCE_DIR/$f")
        if [[ "$actual" != "${ENGRAM_SHARD_SIZE[$f]}" ]]; then
          warn "$ENGRAM_SOURCE_DIR/$f is $actual bytes, expected ${ENGRAM_SHARD_SIZE[$f]}; ignoring local ENGRAM_SOURCE_DIR"
          use_local_engram=0
          break
        fi
      fi
    done
  fi

  mkdir -p "$HEAD_ENGRAM_DIR"
  if [[ $use_local_engram -eq 1 ]]; then
    log "Packing TP=1 Engram shards from local $ENGRAM_SOURCE_DIR into $HEAD_ENGRAM_DIR"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$ENGRAM_SOURCE_DIR:/engram-src:ro" -v "$HEAD_ENGRAM_DIR:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack /engram-src /out --rank 0 --world 1
  else
    command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed: pip install -U huggingface_hub"
    inc=(--include model.safetensors.index.json --include config.json)
    for f in "${shards[@]}"; do inc+=(--include "$f"); done
    log "Downloading Engram shards (${ENGRAM_SHARDS// /, }) from $ENGRAM_ID @ ${ENGRAM_REVISION:0:8} (~203 GB; resumes)"
    if ! hf download "$ENGRAM_ID" ${ENGRAM_REVISION:+--revision "$ENGRAM_REVISION"} --cache-dir "$HF_CACHE/hub" "${inc[@]}" >/dev/null; then
      [[ -n "$ENGRAM_REVISION" ]] || die "$ENGRAM_ID: download failed"
      warn "$ENGRAM_ID: could not reach Hugging Face; checking files already here"
    fi
    ESNAP="$(engram_cache_dir)/snapshots/$(engram_rev)"
    for f in model.safetensors.index.json config.json "${shards[@]}"; do
      [[ -s "$ESNAP/$f" ]] || die "$ENGRAM_ID: $ESNAP/$f is missing"
    done
    for f in "${shards[@]}"; do
      [[ -n "${ENGRAM_SHARD_SIZE[$f]:-}" ]] || continue
      actual=$(stat -L -c %s "$ESNAP/$f")
      [[ "$actual" == "${ENGRAM_SHARD_SIZE[$f]}" ]] || \
        die "$f is $actual bytes, not ${ENGRAM_SHARD_SIZE[$f]}: remove $ESNAP and retry"
    done

    ESNAP_REL="${ESNAP#"$HF_CACHE"/}"
    log "Packing TP=1 Engram shards into $HEAD_ENGRAM_DIR"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$HF_CACHE:/hf:ro" -v "$HEAD_ENGRAM_DIR:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack "/hf/$ESNAP_REL" /out --rank 0 --world 1
  fi
else
  log "Packed TP=1 Engram shards already present in $HEAD_ENGRAM_DIR"
fi

# ---------------------------------------------------------------- 5. runtime assets (token map, rope.bin, Triton AOT)
TP=1 ./scripts/generate_assets.sh

# ---------------------------------------------------------------- 6. prepared marker
write_prepared_marker
log "TP=1 preparation complete!"
