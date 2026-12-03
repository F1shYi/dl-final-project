#!/usr/bin/env bash
# Source this file from every script:   source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
#
# It puts the conda env on PATH and pins every cache to the NVMe volume, so nothing heavy
# (conda packages, pip / Hugging Face / torch-hub caches, temp files) lands on the root disk.

export ACFG_HOME="${ACFG_HOME:-/opt/dlami/nvme/lynn}"            # conda + all caches live under here
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export CONDA_ROOT="$ACFG_HOME/miniforge3"
export CONDA_PREFIX="$CONDA_ROOT/envs/acfg"
export CONDA_PKGS_DIRS="$CONDA_ROOT/pkgs"

export XDG_CACHE_HOME="$ACFG_HOME/.cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR"

export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

# Isolated interpreter (-I): ignores PYTHON* variables, the user site and the current directory, so a
# file sitting inside a downloaded dataset can never be imported by accident. `src/` and `src/musicgen/`
# are importable through a .pth file that setup_env.sh writes into the env. Bytecode goes to the cache,
# which keeps the audiocraft clone byte-for-byte pristine.
PY=(python -I -X "pycache_prefix=$XDG_CACHE_HOME/pycache")
