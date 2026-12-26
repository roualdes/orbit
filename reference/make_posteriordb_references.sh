#!/bin/bash
# Reference moments for the tier 1 posteriordb models, from long Stan runs.
#
# Each model gets CHAINS chains of WARMUP + draws iterations, one process per
# chain (BridgeStan models built without STAN_THREADS share one autodiff
# tape per process), run JOBS at a time. Draws per chain are sized from a
# pilot so every parameter reaches about 100k ESS for both the mean and the
# second moment; target_accept is raised where the pilot diverged.
# Chain files go to output/reference/<model>/ and the pooled moments to
# reference/<model>.json.
#
# Run from the project root:  bash reference/make_posteriordb_references.sh [model ...]
set -euo pipefail

CHAINS=${CHAINS:-8}
WARMUP=${WARMUP:-2000}
JOBS=${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}
BIN=./build/experiments/orbit-reference

# model  target_accept  draws_per_chain  seed   (most expensive first)
TABLE="
diamonds-diamonds                        0.90  65000  101
mcycle_gp-accel_gp                       0.99  80000  102
hudson_lynx_hare-lotka_volterra          0.90  75000  103
earnings-logearn_interaction             0.90  65000  104
gp_pois_regr-gp_pois_regr                0.99  50000  105
low_dim_gauss_mix-low_dim_gauss_mix      0.90  40000  106
arK-arK                                  0.90  45000  107
sblrc-blr                                0.90 125000  108
sblri-blr                                0.90 125000  109
eight_schools-eight_schools_noncentered  0.90 125000  110
Rate_1_data-Rate_1_model                 0.90 125000  111
rosenbrock                               0.90 150000  112
arma11                                   0.90  80000  113
garch                                    0.90  60000  114
"

jobs_file=$(mktemp)
trap 'rm -f "$jobs_file"' EXIT
models=()
while read -r model accept draws seed; do
  [ -z "$model" ] && continue
  if [ $# -gt 0 ]; then
    keep=0
    for m in "$@"; do [ "$m" = "$model" ] && keep=1; done
    [ $keep -eq 1 ] || continue
  fi
  models+=("$model")
  rm -rf "output/reference/$model"
  for ((c = 0; c < CHAINS; c++)); do
    echo "$model $c $accept $draws $seed" >> "$jobs_file"
  done
done <<< "$TABLE"

# Chains of every model share one queue, so the expensive models start first.
xargs -P "$JOBS" -L 1 sh -c '
  '"$BIN"' chain --model "$0" --chain "$1" --target-accept "$2" --draws "$3" \
    --seed "$4" --warmup '"$WARMUP"' --dir "output/reference/$0" \
    > "output/reference/$0.chain$1.log" 2>&1 || echo "chain $1 of $0 failed"
' < <(mkdir -p output/reference; cat "$jobs_file")

for model in "${models[@]}"; do
  "$BIN" combine --model "$model" --dir "output/reference/$model"
done
