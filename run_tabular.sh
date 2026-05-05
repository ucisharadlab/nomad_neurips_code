#!/usr/bin/env bash
# Run a tabular dataset through every method and every epsilon.
# Assumes the caller has activated the project environment and set
# PYTHONPATH to point at this directory (or runs from its parent).
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <dataset>" >&2
  exit 1
fi

DATASET="$1"
METHODS=(nomad role_model cheapest_model cost_cascade frugalgpt routellm \
         automix c3po cascade_routing online_cascade abc trust_or_escalate)
EPSILONS=(0.05 0.10 0.15 0.20)

mkdir -p results

echo "=== Starting $DATASET ==="
for method in "${METHODS[@]}"; do
  for eps in "${EPSILONS[@]}"; do
    result_file="results/${DATASET}_${method}_${eps}.json"
    if [ -f "$result_file" ]; then
      echo "  SKIP $DATASET/$method/eps=$eps (exists)"
      continue
    fi
    echo "  RUN  $DATASET/$method/eps=$eps ..."
    python experiments/exp_tabular.py --dataset "$DATASET" --method "$method" --epsilon "$eps" 2>&1 | tail -1
  done
done
echo "=== Done $DATASET ==="
