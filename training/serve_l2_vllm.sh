#!/usr/bin/env bash
# Serve a merged OpenSkydive L2 thinker model with vLLM (OpenAI-compatible),
# then warm up the vision + audio encoders so the first real request is fast.
# Requires: uv pip install 'vllm[audio]' (PCM16/WAV audio -> Qwen2.5-Omni input_audio).
# Run inside WSL2/Linux where vLLM+CUDA are installed:
#   training/serve_l2_vllm.sh /path/to/qwen25-omni-3b-compact-thinker-fp16
# Then configure OpenSkydive: tier_mode=auto, l2_base_url=http://127.0.0.1:8000/v1,
# l2_model=local-omni, tier_latency_budget_ms=500.
set -euo pipefail
MODEL_DIR="${1:?usage: serve_l2_vllm.sh <merged-thinker-model-dir> [extra vllm serve args...]}"
shift || true
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# If invoked from WSL with a Windows drive path, convert via wslpath.
case "$MODEL_DIR" in
  [A-Za-z]:*)
    if command -v wslpath >/dev/null 2>&1; then
      MODEL_DIR="$(wslpath -a "$MODEL_DIR")"
    fi
    ;;
esac
MODEL_DIR="$(cd "$(dirname "$MODEL_DIR")" && pwd)/$(basename "$MODEL_DIR")"
if [ -z "${VLLM_BIN:-}" ]; then
  if command -v vllm >/dev/null 2>&1; then
    VLLM_BIN="$(command -v vllm)"
  elif [ -x "$HOME/.venv-vllm/bin/vllm" ]; then
    VLLM_BIN="$HOME/.venv-vllm/bin/vllm"
  elif [ -x "$HOME/vllm-env/bin/vllm" ]; then
    VLLM_BIN="$HOME/vllm-env/bin/vllm"
  else
    echo "vllm not found (activate its venv or set VLLM_BIN)" >&2
    exit 127
  fi
fi
PY_BIN="${PY_BIN:-$(dirname "$VLLM_BIN")/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
# An explicit IMAGE_MAX_PIXELS (or MAX_PIXELS) wins over the exported adapter budget.
# Legacy exports without a budget retain the original low-latency setting.
MM_KWARGS="$("$PY_BIN" - "$MODEL_DIR" "${IMAGE_MAX_PIXELS:-${MAX_PIXELS:-}}" "${MIN_PIXELS:-}" <<'PY'
import json
import sys
from pathlib import Path

meta_path = Path(sys.argv[1]) / "export_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
pixels = int(sys.argv[2]) if sys.argv[2] else (meta.get("image_max_pixels") or 65536)
if type(pixels) is not int or pixels <= 0:
    raise SystemExit("IMAGE_MAX_PIXELS must be a positive integer")
min_pixels = int(sys.argv[3]) if sys.argv[3] else min(4096, pixels)
print(json.dumps({"max_pixels": pixels, "min_pixels": min(min_pixels, pixels)}))
PY
)"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
QUANTIZATION="${QUANTIZATION:-}"
EXTRA_ARGS=()

# Auto-detect GPU VRAM: on 12 GB GPUs (e.g. RTX 4070) fp16 weights (~8.84 GiB)
# leave too little headroom alongside Windows WDDM (~2 GiB), so enable online
# FP8 weight quantization and conservative utilization automatically.
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || true)"
  if [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -le 13312 ]; then
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.74}"
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
    QUANTIZATION="${QUANTIZATION:-fp8}"
    EXTRA_ARGS+=(--enforce-eager)
  fi
fi
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.82}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
if [ -n "$QUANTIZATION" ] && [ "$QUANTIZATION" != "none" ]; then
  EXTRA_ARGS+=(--quantization "$QUANTIZATION")
fi

# Ensure exported Thinker safetensors have the `thinker.` prefix vLLM expects.
"$PY_BIN" "$SCRIPT_DIR/fix_vllm_omni_weights.py" "$MODEL_DIR" >/dev/null || true

cleanup() {
  if [ -n "${VPID:-}" ] && kill -0 "$VPID" 2>/dev/null; then
    kill "$VPID" 2>/dev/null || true
    wait "$VPID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name local-omni \
  --dtype float16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-prefix-caching \
  --port "$PORT" --host "$HOST" \
  --disable-log-requests \
  --mm-processor-kwargs "$MM_KWARGS" \
  --limit-mm-per-prompt '{"image": 2, "audio": 1}' \
  "${EXTRA_ARGS[@]}" \
  "$@" &
VPID=$!

READY=0
for _ in $(seq 1 240); do
  if curl -sS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "local-omni"; then
    READY=1
    break
  fi
  if ! kill -0 "$VPID" 2>/dev/null; then
    echo "vLLM exited before becoming ready" >&2
    wait "$VPID" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done
if [ "$READY" = "1" ]; then
  echo "vLLM ready on :${PORT}; warming vision + audio encoders ..."
  "$PY_BIN" "$SCRIPT_DIR/warmup_l2.py" --base-url "http://127.0.0.1:${PORT}/v1" --model local-omni || \
    echo "warning: L2 warmup failed (server still running)" >&2
else
  echo "warning: timed out waiting for vLLM readiness; continuing" >&2
fi
wait "$VPID"
