#!/usr/bin/env python3
"""Stage "augment": turn the raw downloads into what upstream's Augmentation/FeatureHandler read.

Mirrors the notebook's "Downloads audio data for augmentation" and "negative_datasets" cells:
  - MIT RIRs            -> <data>/augmentation/mit_rirs/*.wav      (16 kHz int16)
  - AudioSet bal_train09 -> <data>/augmentation/audioset_16k/*.wav (16 kHz mono int16)
  - FMA xsmall          -> <data>/augmentation/fma_16k/*.wav       (16 kHz mono int16)
  - kahrendt/microwakeword feature zips -> <data>/negative_datasets/<name>/...
Archives are extracted into <data>/augmentation/raw/<name>/ (never executed from), using
tarfile's "data" filter and zip member path checks.

Then writes a few augmented example clips to <run>/augment_preview/ (the notebook's
"Augment a random clip and play it back" cell) using upstream's Augmentation class.
"""
import argparse
import concurrent.futures as cf
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np


def to_16k_int16(src: str, dst: str) -> str:
    import librosa
    import soundfile as sf

    if os.path.exists(dst):
        return "skip"
    try:
        audio, sr = sf.read(src, dtype="float32", always_2d=True)
    except Exception as e:  # corrupt / unsupported files are skipped, as datasets would fail on them
        return f"error {src}: {e}"
    audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    sf.write(dst, (np.clip(audio, -1, 1) * 32767).astype(np.int16), 16000, subtype="PCM_16")
    return "ok"


def convert_dir(files, out_dir: Path, suffix_from: str, workers: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(out_dir / (f.stem + ".wav"))) for f in files]
    errors = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(to_16k_int16, *zip(*jobs), chunksize=8)):
            if res.startswith("error"):
                errors += 1
                print(res, file=sys.stderr)
            if i % 500 == 0:
                print(f"  {out_dir.name}: {i}/{len(jobs)}", flush=True)
    print(f"  {out_dir.name}: {len(list(out_dir.glob('*.wav')))} wavs ({errors} unreadable {suffix_from} skipped)")


def safe_unzip(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise RuntimeError(f"unsafe path in {zip_path}: {m.filename}")
        z.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()

    data = Path(args.data)
    dl = data / "downloads"
    aug = data / "augmentation"
    raw = aug / "raw"

    # 1. MIT RIRs
    rir_out = aug / "mit_rirs"
    if not (rir_out / ".done").exists():
        print("[augment] MIT RIRs")
        convert_dir(sorted((dl / "mit_rirs").glob("*.wav")), rir_out, "wav", args.workers)
        (rir_out / ".done").touch()

    # 2. AudioSet (one balanced-train shard, as in the notebook)
    as_out = aug / "audioset_16k"
    if not (as_out / ".done").exists():
        print("[augment] AudioSet bal_train09")
        as_raw = raw / "audioset"
        if not (as_raw / ".extracted").exists():
            as_raw.mkdir(parents=True, exist_ok=True)
            with tarfile.open(dl / "audioset" / "bal_train09.tar") as t:
                t.extractall(as_raw, filter="data")
            (as_raw / ".extracted").touch()
        convert_dir(sorted(as_raw.glob("**/*.flac")), as_out, "flac", args.workers)
        (as_out / ".done").touch()

    # 3. FMA xsmall
    fma_out = aug / "fma_16k"
    if not (fma_out / ".done").exists():
        print("[augment] FMA xsmall")
        fma_raw = raw / "fma"
        if not (fma_raw / ".extracted").exists():
            safe_unzip(dl / "fma" / "fma_xs.zip", fma_raw)
            (fma_raw / ".extracted").touch()
        convert_dir(sorted(fma_raw.glob("**/*.mp3")), fma_out, "mp3", args.workers)
        (fma_out / ".done").touch()

    # 4. Pre-generated negative features
    neg = data / "negative_datasets"
    for name in ["dinner_party_eval", "dinner_party", "no_speech", "speech"]:
        marker = neg / f".{name}.done"
        if marker.exists():
            continue
        print(f"[augment] unzip {name}.zip")
        safe_unzip(dl / "negative_features" / f"{name}.zip", neg)
        marker.touch()
    for d in sorted(p for p in neg.iterdir() if p.is_dir()):
        splits = {s.name: len(list(s.glob("*_mmap"))) for s in d.iterdir() if s.is_dir()}
        print(f"  negative_datasets/{d.name}: {splits}")

    # 5. Preview (notebook cell "Augment a random clip and play it back")
    gen = Path(args.run_dir) / "generated" / "positive"
    if any(gen.glob("*.wav")):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from features_common import make_augmenter  # noqa: E402
        import pipeline_config  # noqa: E402
        from microwakeword.audio.audio_utils import save_clip
        from microwakeword.audio.clips import Clips

        cfg = pipeline_config.load(args.profile)
        clips = Clips(input_directory=str(gen), file_pattern="*.wav")
        augmenter = make_augmenter(cfg, data)
        out = Path(args.run_dir) / "augment_preview"
        out.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            save_clip(augmenter.augment_clip(clips.get_random_clip()), str(out / f"augmented_{i}.wav"))
        print(f"[augment] wrote 3 preview clips to {out}")
    else:
        print("[augment] no generated positives yet; skipping preview (run stage generate first)")


if __name__ == "__main__":
    main()
