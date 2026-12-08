#!/usr/bin/env bash
# Stage "download": fetch every external artifact the upstream notebook uses, pinned to a revision.
# Each artifact lands in its own directory under $DATA/downloads/<name>/ and nothing is ever executed
# from there. Archives are extracted into separate directories by later stages / below.
#
# Usage: download.sh <DATA_ROOT> [smoke]
set -euo pipefail

DATA="${1:?data root}"
MODE="${2:-full}"
DL="$DATA/downloads"
mkdir -p "$DL"

HF=https://huggingface.co/datasets
# Pinned Hugging Face dataset revisions (commit SHAs on the Hub)
MWW_FEATURES_REV=0da95f94302ca2f4aae3b18fc6560fa6d2bba3d1   # kahrendt/microwakeword (negative spectrogram features)
RIR_REV=b824a1ef2821f112fda0b9cb26e4278c62b425bb            # davidscripka/MIT_environmental_impulse_responses
# agkphysics/AudioSet was converted to Parquet on 2025-10-16 (rev 0c609e8), which removed the
# data/bal_train09.tar the notebook links to. 5a2fa42 is the last revision with the tar layout.
AUDIOSET_REV=5a2fa42a1506470d275a47ff8e1fdac5b364e6ef
FMA_REV=bfef24fd1e1334e4631b917c98e0dbc3dd653ab2            # mchl914/fma_xsmall
# Piper sample generator LibriTTS-R generator checkpoint, exactly the file the notebook downloads.
PIPER_GEN_URL=https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt

fetch() { # fetch <url> <dest-file>
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -s "$dest" && ! -e "$dest.partial" ]]; then
    echo "[download] have $(basename "$dest")"
    return
  fi
  echo "[download] $url"
  touch "$dest.partial"
  curl --fail --location --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
  rm -f "$dest.partial"
}

# 1. Piper generator model (used by stage generate)
fetch "$PIPER_GEN_URL" "$DL/piper_generator/en_US-libritts_r-medium.pt"

# 2. MIT room impulse responses (augmentation)
mkdir -p "$DL/mit_rirs"
if [[ ! -s "$DL/mit_rirs/.complete" ]]; then
  curl --fail -sL "https://huggingface.co/api/datasets/davidscripka/MIT_environmental_impulse_responses/tree/$RIR_REV/16khz" \
    -o "$DL/mit_rirs/listing.json"
  python3 -I -c 'import json,sys; [print(f["path"]) for f in json.load(open(sys.argv[1])) if f["path"].endswith(".wav")]' \
    "$DL/mit_rirs/listing.json" > "$DL/mit_rirs/files.txt"
  while read -r p; do
    fetch "$HF/davidscripka/MIT_environmental_impulse_responses/resolve/$RIR_REV/$p" "$DL/mit_rirs/$(basename "$p")" >/dev/null
  done < "$DL/mit_rirs/files.txt"
  wc -l < "$DL/mit_rirs/files.txt" > "$DL/mit_rirs/.complete"
fi
echo "[download] mit_rirs: $(ls "$DL"/mit_rirs/*.wav | wc -l) wavs"

# 3. Background audio for augmentation (AudioSet one shard + FMA xsmall), as in the notebook
fetch "$HF/agkphysics/AudioSet/resolve/$AUDIOSET_REV/data/bal_train09.tar" "$DL/audioset/bal_train09.tar"
fetch "$HF/mchl914/fma_xsmall/resolve/$FMA_REV/fma_xs.zip" "$DL/fma/fma_xs.zip"

# 4. Pre-generated negative spectrogram features (training negatives + ambient validation)
for f in dinner_party_eval.zip dinner_party.zip no_speech.zip speech.zip; do
  fetch "$HF/kahrendt/microwakeword/resolve/$MWW_FEATURES_REV/$f" "$DL/negative_features/$f"
done

# Checksums for the record
find "$DL" -type f \( -name '*.zip' -o -name '*.tar' -o -name '*.pt' \) -print0 | sort -z | xargs -0 shasum -a 256 \
  | sed "s#$DL/##" | tee "$DL/SHA256SUMS"
