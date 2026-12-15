#!/usr/bin/env bash
# One unattended lab session: play the benchmark, record the Voice PE (all four XMOS taps over
# two passes) and the Mac mic, then score everything and print the report.
#
#   lab/run.sh <label>          e.g. lab/run.sh ac_on   (or ac_off, far, ...)
#   lab/run.sh <label> --quick  28 clips per pass instead of ~74
#
# Needs: Mac lid open (its mic is the reference), Mac near the Voice PE, local network reachable
# (Mullvad "Local network sharing" on). Plays sound out loud for ~11 minutes (quick: ~4).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA=/Users/togume/Projects/oss_projects/ha-voice-preview-training
LABEL="${1:?usage: lab/run.sh <label> [--quick]}"; shift || true
SESSION="$DATA/lab_sessions/$(date +%Y%m%d_%H%M)_$LABEL"

# Fixed playback level so sessions are comparable; the user's volume comes back afterwards
OLD_VOL=$(osascript -e 'output volume of (get volume settings)')
trap 'osascript -e "set volume output volume $OLD_VOL"' EXIT
osascript -e 'set volume output volume 70'
uv run --quiet --no-project --with numpy --with sounddevice python -I "$HERE/bench.py" "$SESSION" --label "$LABEL" "$@"
"$DATA/venv/mww/bin/python" "$HERE/analyze.py" "$SESSION" --part wake 2>&1 | grep -v -i 'warning\|tensorflow\|litert' || true
uv run --quiet --no-project --with numpy --with sherpa-onnx python -I "$HERE/analyze.py" "$SESSION" --part stt
uv run --quiet --no-project --with numpy python -I "$HERE/analyze.py" "$SESSION" --part report
echo "session: $SESSION"
