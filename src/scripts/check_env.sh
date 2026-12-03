#!/usr/bin/env bash
# Sanity check of the environment: locations, versions, GPU, and that the audiocraft clone is untouched.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

echo "env prefix : $CONDA_PREFIX"
echo "caches     : $XDG_CACHE_HOME"
echo "audiocraft : $(git -C "$PROJECT_ROOT/src/musicgen" rev-parse HEAD)"
[ -z "$(git -C "$PROJECT_ROOT/src/musicgen" status --porcelain)" ] && echo "clone      : pristine" || { echo "clone      : MODIFIED"; exit 1; }
"${PY[@]}" - <<'PY'
import sys, torch, torchaudio, numpy, transformers, xformers
import audiocraft, infer_base  # both importable through the .pth file written by setup_env.sh
print("python     :", sys.version.split()[0], "| torch", torch.__version__, "| torchaudio", torchaudio.__version__,
      "| numpy", numpy.__version__, "| transformers", transformers.__version__, "| xformers", xformers.__version__)
print("gpus       :", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
PY
echo "check_env.sh: ok"
