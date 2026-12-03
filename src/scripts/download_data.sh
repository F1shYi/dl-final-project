#!/usr/bin/env bash
# Download the raw datasets into ./dataset/<name>. Archives are staged in the cache directory.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

DATA="$PROJECT_ROOT/dataset"
STAGE="$XDG_CACHE_HOME/downloads"
mkdir -p "$DATA" "$STAGE"

# --- POP909 (MIT licence): 909 pop songs as MIDI with MELODY / BRIDGE / PIANO tracks -----------------
POP909_SHA=d83e6edba6872a704f5d3b8b32f5cb540088dae6
if [ ! -f "$DATA/POP909/index.xlsx" ]; then
    curl -fL --retry 3 -o "$STAGE/POP909-$POP909_SHA.zip" \
        "https://github.com/music-x-lab/POP909-Dataset/archive/$POP909_SHA.zip"
    rm -rf "$STAGE/pop909" && mkdir -p "$STAGE/pop909" "$DATA/POP909"
    unzip -q "$STAGE/POP909-$POP909_SHA.zip" -d "$STAGE/pop909"
    mv "$STAGE/pop909/POP909-Dataset-$POP909_SHA/POP909/"* "$DATA/POP909/"
    cp "$STAGE/pop909/POP909-Dataset-$POP909_SHA/README.md" "$DATA/POP909/README.md"
    rm -rf "$STAGE/pop909"
fi
echo "POP909: $(find "$DATA/POP909" -maxdepth 2 -name '[0-9][0-9][0-9].mid' | wc -l) songs"

# --- Song Describer Dataset: 706 CC-licensed 2-minute tracks with 1.1k captions ---------------------
# (official release is on Zenodo; this Hugging Face mirror by a dataset co-author holds the original files)
SDD_REPO=seungheondoh/eval-song_describer
SDD_REV=696317bc4d2b675c69e3c99d6026033bee27937d
if [ ! -d "$DATA/SongDescriber/audio" ]; then
    mkdir -p "$DATA/SongDescriber"
    huggingface-cli download "$SDD_REPO" --repo-type dataset --revision "$SDD_REV" \
        --local-dir "$DATA/SongDescriber" song_describer.tar.gz data/original-00000-of-00001.parquet README.md
    tar -xzf "$DATA/SongDescriber/song_describer.tar.gz" -C "$DATA/SongDescriber"
    rm -f "$DATA/SongDescriber/song_describer.tar.gz"
fi
echo "SongDescriber: $(find "$DATA/SongDescriber" -name '*.mp3' | wc -l) tracks"
