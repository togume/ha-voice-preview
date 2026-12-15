#!/usr/bin/env bash
# Train a "Hey Nabu" microWakeWord model with upstream's own training code (OHF-Voice/micro-wake-word),
# following notebooks/basic_training_notebook.ipynb stage by stage.
#
#   training/train_hey_nabu.sh [--smoke] <stage>... | all
#
# Stages (in order):
#   setup     fetch pinned upstream sources, install Python (mise) + two uv venvs from lock files
#   download  datasets/models the notebook uses, pinned revisions, each in its own dir   (~7 GB)
#   generate  piper-sample-generator: positives ("hey nabu" variants) + near-miss negatives
#   augment   prepare augmentation corpora (RIR, AudioSet, FMA) + negative feature sets; preview clips
#   features  augmented spectrogram mmaps: generated positives/near-misses + user recordings
#   train     upstream microwakeword.model_train_eval (trains, converts, tests quantized streaming)
#   export    probability cutoff from the validation curve, hey_nabu.tflite + v2 manifest
#   verify    `esphome config` on a temp copy of the firmware YAML pointing at the exported model
#
# Environment:
#   HEY_NABU_DATA      data root (default: ~/Projects/oss_projects/ha-voice-preview-training)
#   HEY_NABU_USER_DIR  user recordings (default: $HEY_NABU_DATA/user; with --smoke, a generated stand-in)
#   HEY_NABU_RUN       run name (default: full | smoke)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="$HERE/scripts"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
DATA="${HEY_NABU_DATA:-$HOME/Projects/oss_projects/ha-voice-preview-training}"

# ---- Pins -------------------------------------------------------------------------------------------
MWW_REPO=OHF-Voice/micro-wake-word
MWW_SHA=4665173cd35f1cff9a61e06fc427f124766c488e      # "Pin dependencies (#98)", 2026-07-06 (main HEAD)
PSG_REPO=rhasspy/piper-sample-generator
PSG_SHA=2971426a55072f7d22fec416ca7800df8bd23207      # v3.2.0 "Update install instructions", 2026-03-12 (master HEAD)
ESPHOME_VERSION=2026.11.0

PROFILE=full
if [[ "${1:-}" == "--smoke" ]]; then PROFILE=smoke; shift; fi
[[ $# -gt 0 ]] || { sed -n '2,22p' "$0"; exit 1; }
RUN="${HEY_NABU_RUN:-$PROFILE}"
RUN_DIR="$DATA/runs/$RUN"
LOGS="$RUN_DIR/logs"
if [[ "$PROFILE" == smoke ]]; then
  USER_DIR="${HEY_NABU_USER_DIR:-$RUN_DIR/user_standin}"
else
  USER_DIR="${HEY_NABU_USER_DIR:-$DATA/user}"
fi

MWW_SRC="$DATA/src/micro-wake-word"
PSG_SRC="$DATA/src/piper-sample-generator"
MWW_PY="$DATA/venv/mww/bin/python"
PSG_PY="$DATA/venv/psg/bin/python"
GEN_MODEL="$DATA/downloads/piper_generator/en_US-libritts_r-medium.pt"
export MWW_SRC PSG_SRC

mkdir -p "$RUN_DIR" "$LOGS" "$DATA/user/positive" "$DATA/user/negative"
cfg() { "$MWW_PY" "$SCRIPTS/pipeline_config.py" "$PROFILE" get "$1"; }
mise_exec() { mise -C "$HERE" exec -- "$@"; }
timed() { # timed <stage> <cmd...>: run, tee log, record wall time
  local stage="$1"; shift
  local t0=$SECONDS
  echo "=== [$RUN] stage $stage: $(date '+%F %T')"
  set +e
  "$@" 2>&1 | tee "$LOGS/$stage.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "$stage $((SECONDS - t0))s rc=$rc $(date '+%F %T')" | tee -a "$RUN_DIR/stage_times.txt"
  [[ $rc -eq 0 ]] || { echo "stage $stage failed (rc=$rc), log: $LOGS/$stage.log"; exit "$rc"; }
}

fetch_tarball() { # fetch_tarball <owner/repo> <sha> <dest>
  local repo="$1" sha="$2" dest="$3"
  if [[ -f "$dest/.pinned_sha" && "$(cat "$dest/.pinned_sha")" == "$sha" ]]; then
    echo "[setup] $repo already at $sha"; return
  fi
  local tmp; tmp="$(mktemp -d)"
  curl --fail -sL "https://codeload.github.com/$repo/tar.gz/$sha" -o "$tmp/src.tar.gz"
  shasum -a 256 "$tmp/src.tar.gz" | sed "s#$tmp/src.tar.gz#$repo@$sha.tar.gz#" | tee -a "$DATA/src/SOURCES.sha256"
  rm -rf "$dest"; mkdir -p "$dest"
  tar xzf "$tmp/src.tar.gz" -C "$dest" --strip-components 1
  echo "$sha" > "$dest/.pinned_sha"
  rm -rf "$tmp"
}

# ---- Stages -----------------------------------------------------------------------------------------
stage_setup() {
  mkdir -p "$DATA/src" "$DATA/venv"
  fetch_tarball "$MWW_REPO" "$MWW_SHA" "$MWW_SRC"
  fetch_tarball "$PSG_REPO" "$PSG_SHA" "$PSG_SRC"
  mise trust "$HERE/mise.toml" >/dev/null
  mise -C "$HERE" install python uv
  local py; py="$(mise_exec python -c 'import sys; print(sys.executable)')"
  for env in mww psg; do
    [[ -x "$DATA/venv/$env/bin/python" ]] || mise_exec uv venv -q --python "$py" "$DATA/venv/$env"
    VIRTUAL_ENV="$DATA/venv/$env" mise_exec uv pip sync -q "$HERE/requirements/$env.lock.txt"
  done
  "$MWW_PY" -c 'import tensorflow as tf, microwakeword.model_train_eval; print("[setup] mww venv: tensorflow", tf.__version__)' 2>&1 | grep '^\[setup\]'
  PYTHONPATH="$PSG_SRC" "$PSG_PY" -c 'import torch, piper_sample_generator.__main__; print("[setup] psg venv: torch", torch.__version__, "mps", torch.backends.mps.is_available())' 2>&1 | grep '^\[setup\]'
}

stage_download() { bash "$SCRIPTS/download.sh" "$DATA"; }

psg() { # run piper-sample-generator from the run dir (never from a download dir)
  ( cd "$RUN_DIR" && PYTHONPATH="$PSG_SRC" "$PSG_PY" -m piper_sample_generator "$@" ) 2>&1 \
    | grep -v -E '^DEBUG|MPS: The constant padding|return torch._C._nn.pad' || true
}

stage_generate() {
  # The generator's config sits next to the checkpoint (it ships in the pinned source tree).
  cp "$PSG_SRC/models/en_US-libritts_r-medium.pt.json" "$GEN_MODEL.json"
  local gen="$RUN_DIR/generated"
  mkdir -p "$gen"
  cfg generation.positive_phrases > "$gen/positive_phrases.txt"
  cfg generation.nearmiss_phrases > "$gen/nearmiss_phrases.txt"

  echo "[generate] espeak-ng phonemes (piper's phonemizer) for every phrase:"
  PYTHONPATH="$PSG_SRC" "$PSG_PY" -I - "$gen/positive_phrases.txt" "$gen/nearmiss_phrases.txt" <<'EOF' | tee "$gen/phonemes.tsv"
import sys
from piper.phonemize_espeak import EspeakPhonemizer
p = EspeakPhonemizer()
for f in sys.argv[1:]:
    for line in open(f):
        t = line.strip()
        if t:
            print(f"{f.rsplit('/', 1)[-1].split('_')[0]}\t{t}\t{' '.join(''.join(s) for s in p.phonemize('en-us', t))}")
EOF

  local bs pos neg spk
  bs="$(cfg generation.batch_size)"; pos="$(cfg generation.positive_samples)"
  neg="$(cfg generation.nearmiss_samples)"; spk="$(cfg generation.max_speakers)"
  for kind in positive nearmiss; do
    local n; [[ $kind == positive ]] && n=$pos || n=$neg
    if [[ "$(find "$gen/$kind" -name '*.wav' 2>/dev/null | wc -l | tr -d ' ')" -ge "$n" ]]; then
      echo "[generate] $kind: already have >= $n clips"; continue
    fi
    rm -rf "$gen/$kind"
    echo "[generate] $kind: $n clips (batch $bs, max speakers $spk)"
    psg "$gen/${kind}_phrases.txt" --model "$GEN_MODEL" --max-samples "$n" --batch-size "$bs" \
      --max-speakers "$spk" --output-dir "$gen/$kind"
    echo "[generate] $kind: $(find "$gen/$kind" -name '*.wav' | wc -l | tr -d ' ') clips"
  done

  "$PSG_PY" -I "$SCRIPTS/asr_check.py" "$gen/asr_check.tsv" "$gen/positive_phrases.txt" "$gen/positive" 8 || true

  if [[ "$PROFILE" == smoke && -z "${HEY_NABU_USER_DIR:-}" ]]; then
    # Exercise the user-recordings hook without real recordings: a few piper clips with different
    # speaker blending, converted to the expected 16 kHz mono 16-bit WAV. Clearly not the user's voice.
    local sd="$RUN_DIR/user_standin"
    rm -rf "$sd" "$gen/standin_raw"; mkdir -p "$sd/positive" "$sd/negative"
    psg "$gen/positive_phrases.txt" --model "$GEN_MODEL" --max-samples 12 --batch-size 12 \
      --slerp-weights 0.1 --length-scales 1.1 --output-dir "$gen/standin_raw/positive"
    printf 'okay nabu\nhey buddy\nhey nana\nhey now\nnabu\nhey google\n' > "$gen/standin_raw/neg.txt"
    psg "$gen/standin_raw/neg.txt" --model "$GEN_MODEL" --max-samples 6 --batch-size 6 \
      --slerp-weights 0.1 --output-dir "$gen/standin_raw/negative"
    for kind in positive negative; do
      for f in "$gen/standin_raw/$kind"/*.wav; do
        ffmpeg -nostdin -loglevel error -y -i "$f" -ar 16000 -ac 1 -sample_fmt s16 "$sd/$kind/standin_$(basename "$f")"
      done
    done
    # One long "room audio" stand-in: 30 s of pink noise (exercises the long-clip split path).
    ffmpeg -nostdin -loglevel error -y -f lavfi -i "anoisesrc=color=pink:duration=30:amplitude=0.05:seed=1" \
      -ar 16000 -ac 1 -sample_fmt s16 "$sd/negative/standin_room.wav"
    echo "[generate] smoke user stand-in: $(ls "$sd/positive" | wc -l | tr -d ' ') positive, $(ls "$sd/negative" | wc -l | tr -d ' ') negative WAVs in $sd"
  fi
}

stage_augment() {
  "$MWW_PY" "$SCRIPTS/prepare_augmentation.py" --data "$DATA" --run-dir "$RUN_DIR" --profile "$PROFILE"
}

stage_features() {
  ( cd "$RUN_DIR" && "$MWW_PY" "$SCRIPTS/make_features.py" --data "$DATA" --run-dir "$RUN_DIR" \
      --profile "$PROFILE" --user-dir "$USER_DIR" )
}

stage_train() {
  "$MWW_PY" "$SCRIPTS/pipeline_config.py" "$PROFILE" dump "$RUN_DIR/pipeline_config.yaml"
  local tcfg; tcfg="$("$MWW_PY" "$SCRIPTS/pipeline_config.py" "$PROFILE" render-training "$RUN_DIR" "$DATA")"
  local args=(); while IFS= read -r a; do args+=("$a"); done < <(cfg model_args)
  # Exactly the notebook's invocation. --restore_checkpoint 1 resumes an interrupted run.
  ( cd "$RUN_DIR" && "$MWW_PY" -m microwakeword.model_train_eval \
      --training_config="$tcfg" \
      --train 1 \
      --restore_checkpoint 1 \
      --test_tf_nonstreaming 0 \
      --test_tflite_nonstreaming 0 \
      --test_tflite_nonstreaming_quantized 0 \
      --test_tflite_streaming 0 \
      --test_tflite_streaming_quantized 1 \
      --use_weights "best_weights" \
      "${args[@]}" ) \
    | tr '\r' '\n' | grep -v '^Validation Batch'
}

stage_export() {
  ( cd "$RUN_DIR" && "$MWW_PY" "$SCRIPTS/export.py" --data "$DATA" --run-dir "$RUN_DIR" --profile "$PROFILE" )
}

stage_verify() {
  bash "$SCRIPTS/verify_esphome.sh" "$REPO_ROOT/firmware/home-assistant-voice-hey-nabu.yaml" \
    "$RUN_DIR/export" "$(cfg model_basename)" "$ESPHOME_VERSION" "$RUN_DIR/verify"
}

ALL=(setup download generate augment features train export verify)
[[ "$1" == all ]] && set -- "${ALL[@]}"
for stage in "$@"; do
  declare -F "stage_$stage" >/dev/null || { echo "unknown stage: $stage (have: ${ALL[*]})"; exit 1; }
  timed "$stage" "stage_$stage"
done
