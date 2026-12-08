#!/usr/bin/env bash
# Stage "verify": ESPHome config validation (no compile, no flash) of a temp copy of the firmware YAML
# whose micro_wake_word model points at the freshly exported model under a temp name.
#
#   verify_esphome.sh <firmware.yaml> <export_dir> <basename> <esphome_version> <work_dir>
set -euo pipefail
FW="$1"; EXPORT="$2"; BASE="$3"; ESPHOME_VERSION="$4"; WORK="$5"
NAME="${BASE}_candidate"

rm -rf "$WORK"; mkdir -p "$WORK/models"
cp "$EXPORT/$BASE.tflite" "$WORK/models/$NAME.tflite"
python3 -I - "$EXPORT/$BASE.json" "$WORK/models/$NAME.json" "$NAME.tflite" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
m["model"] = sys.argv[3]
json.dump(m, open(sys.argv[2], "w"), indent=2)
EOF
YAML="$WORK/$(basename "${FW%.yaml}")-candidate.yaml"
# The Hey Nabu model line, whichever model it currently points at (hey_nabu.json, hey_nabu_own.json, ...)
MODEL_RE='model: models/hey_nabu[A-Za-z0-9_]*\.json'
grep -qE "$MODEL_RE" "$FW" || { echo "firmware YAML has no 'model: models/hey_nabu*.json' line"; exit 1; }
sed -E "s#$MODEL_RE#model: models/$NAME.json#" "$FW" > "$YAML"
# Local external_components (the pre-roll patch) resolve relative to the YAML
if [ -d "$(dirname "$FW")/components" ]; then cp -R "$(dirname "$FW")/components" "$WORK/"; fi
echo "[verify] $YAML -> models/$NAME.json"
diff <(sed 's/^/  /' "$FW") <(sed 's/^/  /' "$YAML") || true

set +e
( cd "$WORK" && mise exec "pipx:esphome@$ESPHOME_VERSION" -- esphome config "$(basename "$YAML")" ) > "$WORK/esphome_config.log" 2>&1
rc=$?
set -e
grep -E "ERROR|Failed|invalid|Configuration is valid" "$WORK/esphome_config.log" | tail -20
echo "[verify] micro_wake_word section as ESPHome resolved it:"
awk '/^micro_wake_word:/{p=1} p&&/^[a-z_]+:/&&!/^micro_wake_word:/{exit} p' "$WORK/esphome_config.log" | head -40
echo "[verify] esphome config exit code: $rc (full log: $WORK/esphome_config.log)"
exit $rc
