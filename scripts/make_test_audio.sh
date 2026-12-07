#!/usr/bin/env bash
# Builds the English / Spanish / code-switched test clips with macOS voices and
# downloads the three Parakeet sherpa-onnx models compared in the README.
# Needs macOS `say`, ffmpeg and curl. Output goes to stt-test/ (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
A=stt-test/audio M=stt-test/models
mkdir -p "$A" "$M"

gen() { # voice name text
  say -v "$1" -o "$A/$2.aiff" "$3"
  ffmpeg -loglevel error -y -i "$A/$2.aiff" -ar 16000 -ac 1 -sample_fmt s16 "$A/$2.wav"
  rm "$A/$2.aiff"
}
gen Samantha en1 "Turn off the office lights and set the kitchen to fifty percent."
gen Paulina es1 "Apaga las luces de la oficina y pon la cocina al cincuenta por ciento."
gen Paulina mix1 "Oye, turn off the kitchen lights y pon música en la sala, please."
gen Paulina mix2 "¿Me puedes decir what's the weather going to be like mañana por la tarde?"
gen Samantha mix3 "Set a timer for ten minutes para la pasta, and remind me to call mi mamá."
gen Samantha p1 "Turn on the living room lamp"
gen Paulina p2 "y baja las persianas del cuarto."
ffmpeg -loglevel error -y -i "$A/p1.wav" -i "$A/p2.wav" \
  -filter_complex "[0:a][1:a]concat=n=2:v=0:a=1" "$A/splice1.wav"
rm "$A/p1.wav" "$A/p2.wav"

for m in v2 v3 ultra; do
  d="sherpa-onnx-nemo-parakeet-tdt-0.6b-$m-int8"
  [ -d "$M/$d" ] || curl -sfL "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$d.tar.bz2" | tar xj -C "$M"
done
echo "Done. Next:"
echo "  for m in stt-test/models/*/; do uv run --no-project --with sherpa-onnx --with numpy python -I scripts/stt_compare.py \$m $A/*.wav; done"
