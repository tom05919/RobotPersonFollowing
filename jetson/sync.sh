#!/bin/bash
# Run on the Mac: copy the Jetson code (this folder) to the Jetson's ~/carlab/jetson.
# Edit here, sync, run there. Never deletes anything on the Jetson.
set -euo pipefail
cd "$(dirname "$0")"
rsync -a --exclude __pycache__ ./ jetson:carlab/jetson/
echo "Synced $(pwd) -> jetson:~/carlab/jetson"
