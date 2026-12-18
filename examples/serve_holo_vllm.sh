#!/usr/bin/env bash
# Keep the original vLLM entry point for installed launchers.
exec bash "$(dirname "$0")/serve_holo.sh" vllm "$@"
