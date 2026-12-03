#!/usr/bin/env bash
# Build the evaluation protocol (clips, prompts, target chromagrams, fixed batches) and the features of the
# real-music reference set. Run once after download_data.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$("${PY[@]}" -c 'from common import gpu; print(gpu.pick_gpus(1)[0])')}"

# pinned third-party code for the VGGish embeddings of the Frechet audio distance
VGGISH="$TORCH_HOME/hub/torchvggish-f3f90969"
if [ ! -d "$VGGISH" ]; then
    git clone -q https://github.com/harritaylor/torchvggish.git "$VGGISH"
    git -C "$VGGISH" checkout -q f3f90969ce8fb77a05d984b892ddf662e8466377
fi

"${PY[@]}" -W ignore -m eval.prepare_data          # outputs/manifests/*.jsonl
"${PY[@]}" -W ignore -m eval.features --reference   # outputs/reference/sdd/*.npz
