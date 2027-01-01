#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$script_dir/../.." && pwd)
work="$script_dir"
python_env=${EVO_PYTHON:-/tmp/evo003}
pairs=${PAIRS:-NZDUSD,USDCAD}
output_dir=${OUTPUT_DIR:-worker-results/worker-2}

source "$python_env/bin/activate"
export LAB="$work"
export DATA="$work/raw"
export FILTER_LIB=${FILTER_LIB:-$python_env/filters.so}
export EXACT=${EXACT:-0}
export PYTHONPATH="$project_root/src:$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2

"$python_env/bin/python" "$work/verify_worker_inputs.py" "$pairs"
exec bash "$work/thermal-run.sh" \
  "$python_env/bin/python" -u "$work/search_regimes.py" \
  --pairs "$pairs" --output-dir "$output_dir"
