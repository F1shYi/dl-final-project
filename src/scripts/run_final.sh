#!/usr/bin/env bash
# The held-out check (one seed), MusicGen as released: 859 POP909 melodies and 656 real-audio melodies from
# Song Describer. Constant scales (joint and separate), the proposal's rule, and the local rules that the
# development phase converged on (docs/exploration/09_local_scale.md), each with its placement control.
#   usage: run_final.sh [pop909|sdd|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
WHAT="${1:-all}"
QUEUE="$(mktemp)"
export ACFG_WORKERS_PER_GPU="${ACFG_WORKERS_PER_GPU:-3}"
Q75=0.07/0.042/0.026/0.021; Q90=0.19/0.1/0.05/0.036   # 75th / 90th percentile of the step evidence per codebook (nats)
M75=0.074/0.043/0.025/0.019                           # 75th percentile of the melody evidence

rules() {  # $1, $2: window lengths of the benchmark's two random-placement controls; "$@" after them: the driver call
    local whole="$1" pre="$2"; shift 2
    "$@" --method static --grid cfg_coef=1.0,1.5,2.0,3.0,6.0                                  # constant joint scale
    "$@" --method dual --set lam_text=3.0 lam_melody=2.0                                      # constant separate scales
    "$@" --method dual --set lam_text=6.0 lam_melody=2.0
    "$@" --method adaptive --set lambda_max=3.0 tau=$Q75                                      # the proposal: scale up with the evidence
    "$@" --method capped --set lambda_max=3.0 tau=$Q90                                        # ... and down with it
    for w in "lo=1,hi=3,pre=0.3,post=0" "lo=1,hi=3,pre=0.2,post=0"; do                        # scale 1 before melody changes
        "$@" --method scheduled --schedule cwindow "$w"
    done
    "$@" --method scheduled --schedule random "lo=1,hi=3,pre=$whole,post=0"                   # ... at random times (control)
    "$@" --method splitlocal --set lam_down=3.0 lo=0.0 hi=$Q75 lam_lo=3.0 lam_hi=1.0          # promotion down with the evidence
    "$@" --method hold --set cfg_coef=3.0 hold=0.2 share=0.5 --grid lam_hold=0.0,-1.0         # promotion hold with its defaults, and with lam_hold = -1
    "$@" --method hold --set cfg_coef=3.0 hold=0.3 share=0.5 lam_hold=-1.0
    "$@" --method hold --set cfg_coef=3.0 hold=0.2 share=0.0 lam_hold=-1.0                    # without the limit on the share
    "$@" --method splitscheduled --set lam_down=3.0 --schedule cwindow "lo=0,hi=3,pre=0.2,post=0"   # (= hold with share=0, lam_hold=0)
    "$@" --method splitscheduled --set lam_down=3.0 --schedule random "lo=0,hi=3,pre=$pre,post=0"   # ... at random times (control)
    "$@" --method clipped --set cfg_coef=6.0 clip=0.1                                         # per candidate
    "$@" --method dual_hold --set hold=0.2 share=0.5 lam_hold=0.0 lam_text=3.0 --grid lam_melody=2.0,3.0   # separate scales + promotion hold
    "$@" --method dual_hold --set hold=0.2 share=0.0 lam_hold=-1.0 lam_text=3.0 lam_melody=3.0
    "$@" --method dualhold --set lam_text=3.0 lam_melody=3.0 --schedule cwindow "lo=0,hi=3,pre=0.2,post=0"   # (= dual_hold with share=0)
    "$@" --method dualsplitlocal --set lam_text=3.0 lam_melody=3.0 lo=0.0 hi=$M75 lam_lo=3.0 lam_hi=1.0
    "$@" --method dualclipped --set lam_text=3.0 lam_melody=6.0 clip=0.25
}

if [ "$WHAT" = pop909 ] || [ "$WHAT" = all ]; then
    P=("${PY[@]}" -W ignore -m eval.run_pop909 --split final --queue "$QUEUE")
    rules 0.3 0.25 "${P[@]}"
    "${P[@]}" --method dual --set lam_text=6.0 lam_melody=3.0
    "${P[@]}" --method dual --set lam_text=1.0 lam_melody=3.0
    "${P[@]}" --method scheduled --schedule window "lo=1,hi=3,pre=0.3,post=0"                 # changes read from the notes
    for w in "lo=0,hi=3,pre=0.25,post=0" "lo=0.5,hi=3,pre=0.25,post=0"; do                    # hold length / scale
        "${P[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "$w"
    done
    "${P[@]}" --method splitscheduled --set lam_down=3.0 --schedule window "lo=0,hi=3,pre=0.25,post=0"
    "${P[@]}" --method dualhold --set lam_text=3.0 lam_melody=3.0 --schedule cwindow "lo=0,hi=3,pre=0.25,post=0"
fi
if [ "$WHAT" = sdd ] || [ "$WHAT" = all ]; then
    S=("${PY[@]}" -W ignore -m eval.run_songdescriber --split final --queue "$QUEUE")
    rules 0.2 0.2 "${S[@]}"
    "${S[@]}" --method splitscheduled --set lam_down=3.0 --schedule cwindow "lo=0,hi=3,pre=0.15,post=0"
fi
seed1() {  # a second seed of the default, the two rules proposed and no guidance; "$@": the driver call
    "$@" --seeds 1 --method static --grid cfg_coef=3.0,1.0
    "$@" --seeds 1 --method hold --set cfg_coef=3.0 hold=0.2 share=0.5 lam_hold=0.0
    "$@" --seeds 1 --method dual_hold --set hold=0.2 share=0.5 lam_hold=0.0 lam_text=3.0 lam_melody=2.0
}
if [ "$WHAT" = pop909 ] || [ "$WHAT" = all ]; then seed1 "${P[@]}"; fi
if [ "$WHAT" = sdd ] || [ "$WHAT" = all ]; then seed1 "${S[@]}"; fi
"${PY[@]}" -W ignore -m eval.runner --launch "$QUEUE"

for benchmark in pop909_final sdd_final; do
    if [ "$WHAT" = "${benchmark%_final}" ] || [ "$WHAT" = all ]; then
        "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0                                  # the tables of the write-up
        "${PY[@]}" -W ignore -m eval.metrics "$benchmark" --seeds 0,1 --name "${benchmark}_2seeds"   # both seeds pooled
    fi
done
