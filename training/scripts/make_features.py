#!/usr/bin/env python3
"""Stage "features": augmented spectrogram features as Ragged MMaps, the way the notebook makes them.

Generated sets (notebook recipe: Clips split 80/10/10, training x2 repetitions with slide_frames=10,
validation x1 with slide_frames=10, testing with slide_frames=1):
  <run>/features/positive/{training,validation,testing,validation_streaming}/wakeword_mmap
  <run>/features/nearmiss/{training,validation,testing}/nearmiss_mmap          (ADDED, hard negatives)

User recordings (ADDED), split deterministically into train / holdout by `features.user.*`:
  <run>/features/user_positive/training/user_positive_mmap      (train takes, N augmented copies each)
  <run>/features/user_positive/{validation,testing}/...           (holdout takes, augmented once)
  <run>/features/user_negative/...                                (same; long room audio split in 3 s chunks)
The clean holdout takes are also listed in <run>/user_holdout.json for the export stage's separate report.
"""
import argparse
import json
import random
import shutil
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config  # noqa: E402
from features_common import make_augmenter  # noqa: E402

from mmap_ninja.ragged import RaggedMmap  # noqa: E402
from microwakeword.audio.clips import Clips  # noqa: E402
from microwakeword.audio.spectrograms import SpectrogramGeneration  # noqa: E402


def write_mmap(out_dir: Path, generator):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    RaggedMmap.from_generator(out_dir=str(out_dir), sample_generator=generator, batch_size=100, verbose=False)
    return len(RaggedMmap(str(out_dir)))


def notebook_sets(name, mmap_name, clips_dir: Path, out_root: Path, cfg, augmenter):
    """The notebook's 'Augment samples and save the training, validation, and testing sets' cell."""
    f = cfg["features"]
    clips = Clips(
        input_directory=str(clips_dir),
        file_pattern="*.wav",
        max_clip_duration_s=None,
        remove_silence=False,
        random_split_seed=f["random_split_seed"],
        split_count=f["split_count"],
    )
    counts = {"clips": len(clips.clips)}
    for split, split_name, repetition, slide in [
        ("training", "train", f["train_repetition"], f["slide_frames"]),
        ("validation", "validation", 1, f["slide_frames"]),
        ("testing", "test", 1, 1),
        # ADDED: the validation clips again, untruncated (slide_frames=1). Upstream's loader ignores this
        # folder name; the export stage uses it for the streaming validation curve.
        ("validation_streaming", "validation", 1, 1),
    ]:
        spectrograms = SpectrogramGeneration(clips=clips, augmenter=augmenter, slide_frames=slide, step_ms=f["step_ms"])
        n = write_mmap(
            out_root / split / mmap_name,
            spectrograms.spectrogram_generator(split=split_name, repeat=repetition),
        )
        counts[split] = {"clips": len(clips.split_clips[split_name]), "spectrograms": n}
        print(f"[features] {name}/{split}: {counts[split]}", flush=True)
    return counts


def check_user_wav(path: Path):
    try:
        with wave.open(str(path)) as w:
            fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
            dur = w.getnframes() / w.getframerate()
    except Exception as e:
        return f"unreadable ({e})", 0.0
    if fmt != (16000, 1, 2):
        return f"expected 16 kHz mono 16-bit, got {fmt[0]} Hz, {fmt[1]} ch, {8 * fmt[2]}-bit (will be resampled/downmixed)", dur
    return None, dur


def split_user(src: Path, link_root: Path, holdout_fraction: float, seed: int):
    files = sorted(p for p in src.glob("*.wav")) if src.is_dir() else []
    problems = {}
    durations = {}
    for p in files:
        msg, dur = check_user_wav(p)
        durations[p.name] = dur
        if msg:
            problems[p.name] = msg
    files = [p for p in files if not str(problems.get(p.name, "")).startswith("unreadable")]
    rng = random.Random(seed)
    shuffled = files[:]
    rng.shuffle(shuffled)
    n_hold = int(round(len(files) * holdout_fraction))
    if len(files) >= 2 and holdout_fraction > 0:
        n_hold = max(1, n_hold)
    holdout, train = shuffled[:n_hold], shuffled[n_hold:]
    if link_root.exists():
        shutil.rmtree(link_root)
    for sub, group in [("train", train), ("holdout", holdout)]:
        d = link_root / sub
        d.mkdir(parents=True)
        for p in group:
            (d / p.name).symlink_to(p.resolve())
    return train, holdout, problems, durations


def user_sets(kind, src: Path, run_dir: Path, cfg, data: Path):
    u = cfg["features"]["user"]
    f = cfg["features"]
    positive = kind == "positive"
    name = f"user_{kind}"
    train, holdout, problems, durations = split_user(
        src,
        run_dir / "user_split" / kind,
        u[f"{kind}_holdout_fraction"],
        u["holdout_seed"],
    )
    for fname, msg in problems.items():
        print(f"[features] WARNING {src / fname}: {msg}")
    out_root = run_dir / "features" / name
    if out_root.exists():
        shutil.rmtree(out_root)
    summary = {
        "source": str(src),
        "train_files": [p.name for p in train],
        "holdout_files": [p.name for p in holdout],
        "total_seconds": round(sum(durations.values()), 1),
    }
    if not train and not holdout:
        print(f"[features] {name}: no WAVs in {src}; feature set skipped")
        return summary

    if positive:
        augmenter = make_augmenter(cfg, data)
        split_s = None
    else:
        # Keep long room recordings whole and cut them into 3 s chunks; short phrases stay as they are.
        augmenter = make_augmenter(cfg, data, augmentation_duration_s=None)
        split_s = 3.0

    plans = []
    if train:
        plans.append(("training", "train", u[f"{kind}_train_repetition"], f["slide_frames"]))
    if holdout:
        plans += [
            ("validation", "holdout", 1, f["slide_frames"]),
            ("testing", "holdout", 1, 1),
            ("validation_streaming", "holdout", 1, 1),
        ]
    for split, sub, repetition, slide in plans:
        clips = Clips(input_directory=str(run_dir / "user_split" / kind / sub), file_pattern="*.wav")
        spectrograms = SpectrogramGeneration(
            clips=clips,
            augmenter=augmenter,
            step_ms=f["step_ms"],
            slide_frames=None if split_s else slide,
            split_spectrogram_duration_s=split_s,
        )
        n = write_mmap(out_root / split / f"{name}_mmap", spectrograms.spectrogram_generator(repeat=repetition))
        summary[split] = {"clips": len(clips.clips), "repetition": repetition, "spectrograms": n}
        print(f"[features] {name}/{split}: {summary[split]}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--user-dir", required=True)
    ap.add_argument("--only", choices=["generated", "user"], help="rebuild only one group")
    args = ap.parse_args()

    data, run_dir, user_dir = Path(args.data), Path(args.run_dir), Path(args.user_dir)
    cfg = pipeline_config.load(args.profile)
    summary_path = run_dir / "features_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if args.only in (None, "generated"):
        augmenter = make_augmenter(cfg, data)
        summary["positive"] = notebook_sets(
            "positive", "wakeword_mmap", run_dir / "generated" / "positive", run_dir / "features" / "positive", cfg, augmenter
        )
        summary["nearmiss"] = notebook_sets(
            "nearmiss", "nearmiss_mmap", run_dir / "generated" / "nearmiss", run_dir / "features" / "nearmiss", cfg, augmenter
        )
    if args.only in (None, "user"):
        summary["user_dir"] = str(user_dir)
        summary["user_positive"] = user_sets("positive", user_dir / "positive", run_dir, cfg, data)
        summary["user_negative"] = user_sets("negative", user_dir / "negative", run_dir, cfg, data)
        holdout = {
            k: [str((user_dir / k / n).resolve()) for n in summary[f"user_{k}"]["holdout_files"]]
            for k in ("positive", "negative")
        }
        (run_dir / "user_holdout.json").write_text(json.dumps(holdout, indent=2))

    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[features] summary -> {summary_path}")


if __name__ == "__main__":
    main()
