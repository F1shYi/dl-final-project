#!/usr/bin/env bash
# Rebuild the figures (docs/figures/*.png) and the result tables (outputs/metrics/*_report.md) from finished runs.
#   usage: make_figures.sh [benchmark ...]      default: pop909_explore pop909_final sdd_final
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUNS="$PROJECT_ROOT/outputs/runs"
[ $# -gt 0 ] || set -- pop909_explore pop909_final sdd_final

for benchmark in "$@"; do
    [ -d "$RUNS/$benchmark" ] || continue
    "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0 > /dev/null
    if [ "${benchmark%%_*}" = pop909 ]; then
        # note-change timing and evidence around melody changes, for the runs the figures show
        timing=()
        for run in static/cfg_coef=1 static/cfg_coef=1.5 static/cfg_coef=3 static/cfg_coef=6 static+zn/cfg_coef=3 \
                   clipped+zn/cfg_coef=3,clip=0 clipped+zn/cfg_coef=3,clip=0.25; do
            [ -f "$RUNS/$benchmark/$run/seed0/DONE" ] && timing+=("$RUNS/$benchmark/$run/seed0")
        done
        "${PY[@]}" -W ignore -m eval.timing_analysis "${timing[@]}" > /dev/null
        "${PY[@]}" -W ignore -m eval.evidence_analysis onsets \
            "$RUNS/$benchmark/static/cfg_coef=1/seed0" "$RUNS/$benchmark/static/cfg_coef=3/seed0" > /dev/null
    fi
    "${PY[@]}" -W ignore -m eval.plot_figures "$benchmark"
    "${PY[@]}" -W ignore -m eval.report "$benchmark" > "$PROJECT_ROOT/outputs/metrics/${benchmark}_report.md"
    echo "wrote outputs/metrics/${benchmark}_report.md"
done
