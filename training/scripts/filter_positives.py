#!/usr/bin/env python3
"""Drop generated "Hey Nabu" clips that a speech recognizer says are something else.

piper-sample-generator occasionally mispronounces the phrase (e.g. "He never will").
Training on those teaches the model a sloppier target. This transcribes every clip
with a local sherpa-onnx Parakeet model and MOVES (never deletes) clips that clearly
don't sound like "hey nabu" into <dir>_rejected/, writing a TSV of every decision.

Rule (deliberately loose; ASR spells "nabu" many ways: Naboo, now boo, nah boo):
keep if the transcript, lowercased with non-letters removed, starts with h or a
(hey/hay/hi/a) and has an "n ... b" within 3 letters (nab, nob, nahb, nowb).

  filter_positives.py <parakeet_model_dir> <wav_dir> [--dry-run]
"""
import re
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

KEEP = re.compile(r"n[a-z]{0,3}b")


def keep(text: str) -> bool:
    s = re.sub(r"[^a-z]", "", text.lower())
    return bool(s) and s[0] in "ha" and bool(KEEP.search(s))


def main():
    model, wav_dir = Path(sys.argv[1]), Path(sys.argv[2])
    dry = "--dry-run" in sys.argv
    rej_dir = wav_dir.with_name(wav_dir.name + "_rejected")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model / "encoder.int8.onnx"), decoder=str(model / "decoder.int8.onnx"),
        joiner=str(model / "joiner.int8.onnx"), tokens=str(model / "tokens.txt"),
        model_type="nemo_transducer", num_threads=4,
    )
    files = sorted(wav_dir.glob("*.wav"), key=lambda p: (len(p.stem), p.stem))
    rows, rejected = ["file\ttranscript\tkeep"], 0
    for i, p in enumerate(files):
        with wave.open(str(p)) as w:
            sr = w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        s = rec.create_stream()
        s.accept_waveform(sr, a)
        rec.decode_stream(s)
        text = s.result.text.strip()
        ok = keep(text)
        rows.append(f"{p.name}\t{text}\t{int(ok)}")
        if not ok:
            rejected += 1
            if not dry:
                rej_dir.mkdir(exist_ok=True)
                shutil.move(str(p), rej_dir / p.name)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(files)} done, {rejected} rejected", flush=True)
    (wav_dir.parent / f"{wav_dir.name}_asr_filter.tsv").write_text("\n".join(rows) + "\n")
    print(f"total {len(files)}, rejected {rejected} ({100 * rejected / max(len(files), 1):.1f}%)"
          f"{' (dry run, nothing moved)' if dry else f', moved to {rej_dir}'}")


if __name__ == "__main__":
    main()
