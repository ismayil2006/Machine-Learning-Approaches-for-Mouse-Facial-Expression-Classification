#!/bin/bash
# End-to-end check on synthetic data (CPU, ~2 min with --skip-cnn, ~15 min with CNNs).
set -e
cd "$(dirname "$0")/.."
python tools/make_fake_data.py --out /tmp/fake
python run_final.py all --frames /tmp/fake/dolensek --crop 0 0 512 384 \
    --root /tmp/fake/tanaka --per-class 60 --epochs 2 --seeds 0 1 --workers 0 \
    --out /tmp/smoke ${1:---skip-cnn}
test -f /tmp/smoke/SUMMARY.md && echo "SMOKE TEST PASSED"
