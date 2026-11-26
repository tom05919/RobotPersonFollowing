#!/bin/bash
# Every test that runs without the robot: firmware host tests (Mac's cc), then
# the Python tests in sim/, jetson/ and tools/ (stdlib unittest). About a minute.
set -euo pipefail
cd "$(dirname "$0")/.."
(cd firmware && make -s test)
for d in sim jetson tools; do
    echo "== $d"
    python3 -m unittest discover -s "$d" -p 'test_*.py'
done
