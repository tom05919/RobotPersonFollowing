#!/bin/bash
# The talking robot's language model: Qwen3 1.7B (1.1 GB) in llama.cpp's server, on
# the GPU, for this computer only. jetson/voice.py talks to it; without it the robot
# still takes its usual commands and answers with written lines.
#
# --cache-ram 0: it would keep old prompts in up to 8 GB; the Jetson has 7.5 and no swap.
#
# Needs llama-server on the PATH. Mac: brew install llama.cpp. Jetson: README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
exec llama-server -m models/voice/Qwen3-1.7B-Q4_K_M.gguf --host 127.0.0.1 --port "${1:-8080}" \
    --ctx-size 4096 --parallel 1 --n-gpu-layers 99 --jinja --cache-ram 0
