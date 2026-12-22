#!/usr/bin/env bash
# Reproduce every result. CPU-only; a few minutes total.
set -e
export PYTHONPATH=.
echo "== correctness: Woodbury == dense natural gradient =="; python3 tests/test_woodbury.py
echo; echo "== Direction 1a: optimizer comparison ==";        python3 experiments/compare_optimizers.py
echo; echo "== Direction 1b: stability vs mass ==";           python3 experiments/stability.py
echo; echo "== Direction 3: Woodbury vs naive scaling ==";    python3 experiments/scaling.py
echo; echo "== Direction 2: graph-structured module ==";      python3 experiments/graph_demo.py
echo; echo "== Direction 4: attention / sequence ==";         python3 experiments/sequence_demo.py
