#!/usr/bin/env bash
# One-time setup. Everything heavy goes to $ACFG_HOME (default /opt/dlami/nvme/lynn): Miniforge, the
# `acfg` conda env and all caches. The audiocraft clone is checked out at a pinned commit, never
# edited and never pip-installed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

AUDIOCRAFT_SHA=896ec7c47f5e5d1e5aa1e4b260c4405328bf009d

# 1. Miniforge (batch mode: no `conda init`, nothing written to shell profiles)
if [ ! -x "$CONDA_ROOT/bin/conda" ]; then
    installer="$XDG_CACHE_HOME/downloads/Miniforge3-Linux-x86_64.sh"
    mkdir -p "$(dirname "$installer")"
    curl -fL --retry 3 -o "$installer" \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$installer" -b -p "$CONDA_ROOT"
fi

# 2. conda env: Python 3.12 + ffmpeg
if [ ! -x "$CONDA_PREFIX/bin/python" ]; then
    "$CONDA_ROOT/bin/conda" create -y -p "$CONDA_PREFIX" -c conda-forge --override-channels python=3.12 ffmpeg
fi

# 3. pinned Python packages. xformers is imported (but not used for attention) by audiocraft; the build
#    matching this torch is installed without its dependency resolution so that torch stays pinned.
python -m pip install -r "$PROJECT_ROOT/requirements.txt"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 xformers==0.0.36 mslk==1.4.0+cu130

# 4. pristine audiocraft clone at the pinned commit
if [ ! -d "$PROJECT_ROOT/src/musicgen/.git" ]; then
    git clone https://github.com/facebookresearch/audiocraft.git "$PROJECT_ROOT/src/musicgen"
fi
git -C "$PROJECT_ROOT/src/musicgen" checkout --quiet "$AUDIOCRAFT_SHA"

# 5. make `src/` and `src/musicgen/` importable from the env (ours first), independent of cwd / PYTHONPATH
site="$(python -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "import sys; sys.path[:0] = ['$PROJECT_ROOT/src', '$PROJECT_ROOT/src/musicgen']" > "$site/acfg_project.pth"

echo "setup_env.sh: done. Next: bash src/scripts/check_env.sh"
