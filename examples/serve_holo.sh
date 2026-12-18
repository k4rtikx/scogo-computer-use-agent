#!/usr/bin/env bash
# Run inside Ubuntu / WSL2. Keep the engine local and the policy gateway separate.
set -euo pipefail
umask 077
engine=${1:?usage: serve_holo.sh vllm|sglang [--status|--stop|MODEL_DIR]}
shift
case "$engine" in
  vllm) name=vLLM; bin=${VLLM_BIN:-"$HOME/.venv-vllm/bin/vllm"} ;;
  sglang) name=SGLang; bin=${SGLANG_PYTHON:-"$HOME/.venv-sglang/bin/python"} ;;
  *) echo "Unknown engine" >&2; exit 2 ;;
esac
state="$HOME/.cache/openskydive/holo-$engine.pid"
running() {
  [[ -f "$state" ]] && read -r pid started <"$state" &&
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/stat" ]] &&
    [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$started" ]] &&
    grep -Fzxq -- "$bin" "/proc/$pid/cmdline" &&
    grep -Fzxq 'holo-3.1-4b' "/proc/$pid/cmdline"
}
case "${1:-}" in
  --status)
    if running; then echo "Holo $name running (PID $pid)"; else echo "Holo $name not managed here"; fi
    exit 0 ;;
  --stop)
    if running; then
      kill -TERM "$pid"
      for i in {1..90}; do
        if ! running; then echo "Holo $name stopped"; exit 0; fi
        sleep 1
      done
      echo "Timed out waiting for Holo $name" >&2
      exit 1
    fi
    echo "Holo $name not managed here"
    exit 0 ;;
esac
model=${1:-"$HOME/models/Holo-3.1-4B-openskydive-1080"}
[[ -x "$bin" ]] || { echo "Missing $name executable at $bin" >&2; exit 1; }
[[ -f "$model/config.json" && -f "$model/chat_template.jinja" ]] || {
  echo "Expected a local merged Holo checkpoint with its tokenizer and chat template" >&2
  exit 1
}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$(dirname "$state")"
exec 9>"$state.lock"
flock -n 9 || { echo "A Holo server is already starting or running" >&2; exit 1; }
if running; then echo "Holo $name is already running" >&2; exit 1; fi
echo "$$ $(awk '{print $22}' "/proc/$$/stat")" >"$state"
if [[ "$engine" == sglang ]]; then
  # Use the venv toolchain on WSL installations without a system CUDA toolkit.
  export PATH="$(dirname "$bin"):$PATH"
  if [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
    nvcc=$("$bin" -c 'from pathlib import Path; import sysconfig; print(next(Path(sysconfig.get_paths()["purelib"]).glob("nvidia/cu*/bin/nvcc"), ""))')
    if [[ -x "$nvcc" ]]; then
      export CUDA_HOME="$(dirname "$(dirname "$nvcc")")"
      export PATH="$CUDA_HOME/bin:$PATH"
    fi
  fi
  exec "$bin" -m sglang.launch_server \
    --model-path "$model" --served-model-name holo-3.1-4b \
    --host 127.0.0.1 --port 30000 --enable-multimodal \
    --dtype bfloat16 --quantization fp8 --mem-fraction-static 0.69 \
    --context-length 4096 --max-running-requests 1 --max-total-tokens 8192 \
    --chunked-prefill-size 3072 --max-mamba-cache-size 24 \
    --attention-backend triton --linear-attn-backend triton --mm-attention-backend sdpa \
    --sampling-backend pytorch --grammar-backend xgrammar --enable-cache-report \
    --disable-prefill-cuda-graph --cuda-graph-max-bs-decode 1 \
    --mm-process-config '{"image":{"max_pixels":2097152,"min_pixels":4096}}' \
    --log-level-http warning
fi
exec "$bin" serve "$model" \
  --served-model-name holo-3.1-4b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --quantization fp8_per_channel --load-format safetensors \
  --gpu-memory-utilization 0.67 --max-model-len 4096 --max-num-seqs 1 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-prompt-tokens-details --max-num-batched-tokens 3072 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2097152,"shortest_edge":4096}}' \
  --mm-processor-cache-gb 0.25 --default-chat-template-kwargs '{"enable_thinking":false}' \
  --disable-log-requests --disable-uvicorn-access-log
