#!/bin/bash
# Run on the Mac: copy the Jetson code (this folder) to the Jetson's ~/carlab/jetson.
# Edit here, sync, run there. Never deletes anything on the Jetson.
set -euo pipefail
cd "$(dirname "$0")"
rsync -a --exclude __pycache__ ./ jetson:carlab/jetson/
# rsync copies the Mac's 644/755, which caps the ACLs that give other users
# (ty) write access. Put group write back; with ACLs it is that cap.
ssh jetson 'find carlab/jetson -user "$USER" -exec chmod g+rwX {} +'
echo "Synced $(pwd) -> jetson:~/carlab/jetson"
