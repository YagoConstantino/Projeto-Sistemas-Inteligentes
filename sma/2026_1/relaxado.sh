#!/usr/bin/env bash

# ============================================================
# Exploracao - Cenario relaxado
# ============================================================

set -euo pipefail

cd "$(dirname "$(realpath "$0")")"

mkdir -p results

python -B run_exploration.py \
    --scenario 75x75_410v \
    --energy 4000 \
    --output "results/relaxado_$(date +%Y%m%d_%H%M%S)"
