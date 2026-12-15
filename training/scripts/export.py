#!/usr/bin/env python3
"""Stage "export": validation curve -> probability_cutoff, then hey_nabu.tflite + v2 manifest.

The model is upstream's quantized streaming export (trained/tflite_stream_state_internal_quant/
stream_state_internal_quant.tflite), i.e. what the notebook tells you to download for ESPHome.

The curve is computed with upstream's own inference + metric code, mirroring
test.tflite_streaming_model_roc (moving average over `sliding_window_size` probabilities, 25-slice
cooldown after an accept), but on the *validation* splits and per data set:
  - FAPH: false accepts/hour on validation_ambient (dinner_party_eval, long real recordings)
  - FRR:  false rejection rate on generated positive validation clips (<set>/validation_streaming)
  - user positive holdout FRR (reported separately), near-miss and user-negative false accept rates
probability_cutoff = lowest cutoff (0.01 grid) with FAPH <= export.target_faph at it and every higher cutoff.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config  # noqa: E402

from microwakeword.data import MmapFeatureGenerator  # noqa: E402
from microwakeword.inference import Model  # noqa: E402
from microwakeword.test import compute_false_accepts_per_hour  # noqa: E402

CUTOFFS = np.round(np.arange(0, 1.01, 0.01), 2)
IGNORE_SLICES_AFTER_ACCEPT = 25  # upstream tflite_streaming_model_roc default


def provider(path, mode_truth, tcfg):
    return MmapFeatureGenerator(
        path=path,
        label=mode_truth,
        sampling_weight=0.0,
        penalty_weight=1.0,
        truncation_strategy="none",
        stride=tcfg["stride"],
        step=tcfg["window_step_ms"] / 1000.0,
    )


def spectrograms(prov, mode):
    return list(prov.get_feature_generator(mode, features_length=0, truncation_strategy="none"))


def streaming_validation_specs(features_dir):
    """The validation clips without slide_frames copies, written by make_features.py to
    <set>/validation_streaming/ (the regular validation/ split holds 10 shifted copies per clip, some
    missing the last 90 ms, which is right for upstream's nonstreaming validator but not here)."""
    from mmap_ninja.ragged import RaggedMmap

    specs = []
    for m in sorted(Path(features_dir, "validation_streaming").glob("*_mmap")):
        r = RaggedMmap(str(m))
        specs += [r[i] for i in range(len(r))]
    return specs


def clip_max_probs(model, specs, window):
    """Per clip: max moving-average probability (upstream's positive-sample scoring)."""
    out = []
    for s in specs:
        p = np.asarray(model.predict_spectrogram(s))[IGNORE_SLICES_AFTER_ACCEPT:]
        if len(p) < window:
            p = np.asarray(model.predict_spectrogram(s))
        if len(p) < window:
            out.append(float(p.max()) if len(p) else 0.0)
            continue
        out.append(float(sliding_window_view(p, window).mean(axis=-1).max()))
    return np.array(out)


def accept_rate(max_probs, cutoffs):
    if len(max_probs) == 0:
        return [None] * len(cutoffs)
    return [float(np.mean(max_probs > c)) for c in cutoffs]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure_arena(tflite: Path, out_dir: Path):
    """Optional: tensor arena bytes with the TFLM reference interpreter (Linux-only wheel) in an
    OrbStack/Docker linux/amd64 container. Returns None when unavailable."""
    if os.environ.get("HEY_NABU_SKIP_ARENA") or not shutil.which("docker"):
        return None
    script = Path(__file__).resolve().parent / "measure_arena.py"
    cmd = [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "-v", f"{tflite.parent}:/model:ro", "-v", f"{script}:/measure_arena.py:ro",
        "python:3.12-slim", "sh", "-c",
        "pip install -q --disable-pip-version-check --root-user-action=ignore tflite-micro==0.dev20261203154019 >/dev/null 2>&1"
        f" && python /measure_arena.py /model/{tflite.name}",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except Exception as e:
        print(f"[export] arena measurement skipped: {e}")
        return None
    (out_dir / "arena_measurement.log").write_text(res.stdout + res.stderr)
    import re
    m = re.search(r"Arena allocation total (\d+) bytes", res.stdout + res.stderr)
    if m:
        return int(m.group(1))
    print(f"[export] arena measurement failed (see {out_dir / 'arena_measurement.log'})")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = pipeline_config.load(args.profile)
    ex = cfg["export"]
    tcfg = yaml.load((run_dir / "trained" / "training_config.yaml").read_text(), yaml.Loader)
    tflite = run_dir / "trained" / "tflite_stream_state_internal_quant" / "stream_state_internal_quant.tflite"
    window = ex["sliding_window_size"]
    model = Model(str(tflite), stride=tcfg["stride"])
    print(f"[export] model {tflite} stride={tcfg['stride']} input slices={model.input_feature_slices} quantized={model.is_quantized_model}")

    feats = {Path(f["features_dir"]).name: f["features_dir"] for f in tcfg["features"]}
    feats_by_dir = {f["features_dir"]: f for f in tcfg["features"]}

    # --- ambient FAPH (validation_ambient of every set that has one, i.e. dinner_party_eval)
    ambient_probs, ambient_hours = [], 0.0
    for d in feats_by_dir:
        prov = provider(d, False, tcfg)
        if prov.get_mode_size("validation_ambient") == 0:
            continue
        for s in spectrograms(prov, "validation_ambient"):
            p = np.asarray(model.predict_spectrogram(s))
            if len(p) >= window:
                ambient_probs.append(sliding_window_view(p, window).mean(axis=-1))
        ambient_hours += prov.get_mode_duration("validation_ambient") / 3600.0
    faph = compute_false_accepts_per_hour(
        ambient_probs, CUTOFFS, IGNORE_SLICES_AFTER_ACCEPT, stride=tcfg["stride"], step_s=tcfg["window_step_ms"] / 1000
    )
    print(f"[export] ambient validation: {len(ambient_probs)} tracks, {ambient_hours:.2f} h")

    def scores(name, truth):
        if name not in feats:
            return np.array([]), 0
        specs = streaming_validation_specs(feats[name])
        return clip_max_probs(model, specs, window), len(specs)

    pos, n_pos = scores("positive", True)
    upos, n_upos = scores("user_positive", True)
    near, n_near = scores("nearmiss", False)
    uneg, n_uneg = scores("user_negative", False)

    frr = [1 - r for r in accept_rate(pos, CUTOFFS)] if n_pos else [None] * len(CUTOFFS)
    ufrr = [1 - r for r in accept_rate(upos, CUTOFFS)] if n_upos else [None] * len(CUTOFFS)
    nfa = accept_rate(near, CUTOFFS)
    ufa = accept_rate(uneg, CUTOFFS)

    # --- choose cutoff
    target = ex["target_faph"]
    ok = faph <= target + 1e-12
    chosen = None
    for i in range(len(CUTOFFS)):
        if ok[i:].all():
            chosen = i
            break
    chosen = min(chosen if chosen is not None else len(CUTOFFS) - 1, len(CUTOFFS) - 2)  # cap at 0.99
    cutoff = float(CUTOFFS[chosen])

    def fmt(v, pct=True):
        return "   -  " if v is None else (f"{100 * v:6.2f}" if pct else f"{v:6.2f}")

    header = (
        f"cutoff  FAPH_ambient  FRR%_val_pos(n={n_pos})  FRR%_user_holdout(n={n_upos})  "
        f"FA%_nearmiss_val(n={n_near})  FA%_user_neg_holdout(n={n_uneg})"
    )
    lines = [header]
    rows = []
    for i, c in enumerate(CUTOFFS):
        rows.append(
            {"cutoff": float(c), "faph_ambient": float(faph[i]), "frr_val_positive": frr[i], "frr_user_holdout": ufrr[i],
             "fa_nearmiss_val": nfa[i], "fa_user_negative_holdout": ufa[i]}
        )
        if i % 5 == 0 or i == chosen or c >= 0.9:
            mark = "  <== probability_cutoff" if i == chosen else ""
            lines.append(f"  {c:.2f}   {faph[i]:9.3f}   {fmt(frr[i])}   {fmt(ufrr[i])}   {fmt(nfa[i])}   {fmt(ufa[i])}{mark}")
    curve = "\n".join(lines)
    print("[export] validation curve (quantized streaming tflite, sliding window %d):\n%s" % (window, curve))

    # --- arena + manifest
    out = run_dir / "export"
    out.mkdir(exist_ok=True)
    base = cfg["model_basename"]
    shutil.copyfile(tflite, out / f"{base}.tflite")
    arena = measure_arena(out / f"{base}.tflite", out)
    arena_size = ex["tensor_arena_size"]
    if arena:
        # measured on the TFLM reference kernels; round up to the next 1 KiB plus 1 KiB headroom
        arena_size = int(math.ceil(arena / 1024.0) * 1024 + 1024)
        print(f"[export] TFLM reference interpreter arena allocation total={arena} bytes -> tensor_arena_size={arena_size}")
    else:
        print(f"[export] tensor_arena_size from config: {arena_size}")

    manifest = {
        "type": "micro",
        "wake_word": cfg["wake_word"],
        "author": cfg["author"],
        "website": cfg["website"],
        "model": f"{base}.tflite",
        "trained_languages": cfg["trained_languages"],
        "version": 2,
        "micro": {
            "probability_cutoff": cutoff,
            "sliding_window_size": window,
            "feature_step_size": ex["feature_step_size"],
            "tensor_arena_size": arena_size,
            "minimum_esphome_version": ex["minimum_esphome_version"],
        },
    }
    (out / f"{base}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "validation_curve.txt").write_text(curve + "\n")
    metrics = {
        "profile": args.profile,
        "probability_cutoff": cutoff,
        "target_faph": target,
        "at_cutoff": rows[chosen],
        "ambient_validation_hours": ambient_hours,
        "counts": {"val_positive_clips": n_pos, "user_holdout_clips": n_upos,
                   "nearmiss_val_clips": n_near, "user_negative_holdout_spectrograms": n_uneg,
                   "ambient_tracks": len(ambient_probs)},
        "tensor_arena_used_bytes_measured": arena,
        "curve": rows,
        "files": {},
    }
    for f in (f"{base}.tflite", f"{base}.json"):
        p = out / f
        metrics["files"][f] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        print(f"[export] {p}  {p.stat().st_size} bytes  sha256 {sha256(p)}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[export] manifest:\n{json.dumps(manifest, indent=2)}")

    roc = run_dir / "trained" / "tflite_stream_state_internal_quant" / "tflite_streaming_roc.txt"
    if roc.exists():
        print(f"[export] upstream test-set ROC ({roc}):\n{roc.read_text()}")


if __name__ == "__main__":
    main()
