#!/bin/bash
# Downloads what the talking robot (jetson/voice.py) needs into models/voice:
# about 1.3 GB, most of it the language model. Run it on the Jetson, or on a Mac.
# Files already there are left alone; every download is checked against its SHA-256.
#
#   bash jetson/setup/voice_models.sh            for the robot
#   bash jetson/setup/voice_models.sh --sim      also the voices of the people in sim/run_voice.py
#
# Licences: Moonshine MIT, Qwen3 and Kokoro Apache 2.0, the others in their folders.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p models/voice && cd models/voice
SHERPA=https://github.com/k2-fsa/sherpa-onnx/releases/download
QWEN=https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222

get() {   # get <url> <sha256>: the file, or the folder in the archive
    local file=${1##*/} made
    made=${file%.tar.bz2}
    [ -e "$made" ] && { echo "have $made"; return; }
    echo "getting $made"
    curl -fL --retry 5 --retry-all-errors --progress-bar -o "$file.part" "$1"
    local sum
    sum=$( (sha256sum "$file.part" 2>/dev/null || shasum -a 256 "$file.part") | cut -d' ' -f1)
    [ "$sum" = "$2" ] || { echo "$file: wrong checksum $sum, kept as $file.part"; exit 1; }
    mv "$file.part" "$file"
    case $file in *.tar.bz2) tar xjf "$file" && rm "$file";; esac
}

# voice detection, stop word, speech to text
get $SHERPA/asr-models/silero_vad.onnx 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6
get $SHERPA/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2 f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a
get $SHERPA/asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2 43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891
# the robot's voice, how words sound, how numbers are read
get $SHERPA/tts-models/vits-piper-en_GB-alan-medium.tar.bz2 a48d4017da0f77668b27bed63fe6e04dd64c6397e1fadad4f460efb0ef7c9012
get $SHERPA/tts-models/lexicon-en-us.txt 8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a
get $SHERPA/tts-models/english-tn.tar.bz2 d8155f6f4ce83840b740061691594beff9d2d6513e254c727022152457b8d3d0
# the language model (jetson/run_llm.sh)
get $QWEN/Qwen3-1.7B-Q4_K_M.gguf b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897
if [ "${1:-}" = --sim ]; then
    get $SHERPA/tts-models/kokoro-int8-en-v0_19.tar.bz2 c9f0dd393615805b0bab050c340834d5e684e732aec91c0e860cd30e982c08bd
fi
echo "models/voice is complete"
