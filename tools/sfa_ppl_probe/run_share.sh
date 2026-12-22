#!/usr/bin/env bash
# Run from the standalone tools/sfa_ppl_probe copy, inside the original container.
set -euo pipefail
umask 077
if (( $# < 6 || $# > 7 )); then
    echo "Usage: bash run_share.sh MODEL DATA AGENT DYNAMIC_ROOT WEEKEND_ROOT NEW_ROOT [UNTIL_WITH_TIMEZONE]" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
inputs=(--suite joint-share --data "${2:?}" --agent-data "${3:?}" --dynamic-run "${4:?}" --weekend-run "${5:?}")
model=${1:?}
root=${6:?}
deadline=()
if (( $# == 7 )); then
    deadline=(--until "${7:?}")
fi
python -B lab.py check "${inputs[@]}"
python -B verify.py
python -Bu lab.py run "${inputs[@]}" --model "$model" --out "$root" --timeout 1200 --resume "${deadline[@]}"
if [[ -f "$root/protocol.json" ]]; then
    python -B share_report.py --out "$root"
fi
