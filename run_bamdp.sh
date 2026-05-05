#!/usr/bin/env bash
# Run the online BAMDP variant on one dataset across oracle modes and epsilons.
# Assumes the caller has activated the project environment and set
# PYTHONPATH to point at this directory (or runs from its parent).
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <dataset>" >&2
  exit 1
fi

DATASET="$1"
ORACLE_MODES=(role_model ground_truth)
EPSILONS=(0.05 0.10 0.15 0.20)

mkdir -p results/bamdp

echo "=== Starting BAMDP $DATASET ==="
for oracle in "${ORACLE_MODES[@]}"; do
  for eps in "${EPSILONS[@]}"; do
    result_file="results/bamdp/${DATASET}_bamdp_${oracle}_${eps}.json"
    if [ -f "$result_file" ]; then
      echo "  SKIP $DATASET/bamdp/$oracle/eps=$eps (exists)"
      continue
    fi
    echo "  RUN  $DATASET/bamdp/$oracle/eps=$eps ..."
    python experiments/exp_bamdp.py --dataset "$DATASET" --oracle_mode "$oracle" --epsilon "$eps" 2>&1 | tail -1
  done
done
echo "=== Done BAMDP $DATASET ==="
