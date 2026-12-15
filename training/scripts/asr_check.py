#!/usr/bin/env python3
"""Optional sanity check: transcribe a few generated clips with a local ASR (mlx_whisper CLI).

We cannot listen to the samples, so we (1) print espeak-ng phonemes for every phrase (piper's own
phonemizer, run by the generate stage) and (2) transcribe a handful of clips here. Skipped
silently when mlx_whisper is not installed.

  asr_check.py <out.tsv> <phrases.txt> <wav_dir> [count]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = "mlx-community/whisper-large-v3-turbo"


def main():
    out, phrases_file, wav_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    exe = shutil.which("mlx_whisper")
    if not exe:
        print("[asr] mlx_whisper not found; skipping ASR spot check")
        return
    phrases = [p.strip() for p in phrases_file.read_text().splitlines() if p.strip()]
    rows = ["file\tphrase\ttranscript"]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(count):
            wav = wav_dir / f"{i}.wav"
            if not wav.exists():
                break
            subprocess.run(
                [exe, "--model", MODEL, "--language", "en", "--output-format", "txt",
                 "--output-dir", tmp, "--verbose", "False", str(wav)],
                check=True, capture_output=True, cwd=tmp,
            )
            text = (Path(tmp) / f"{i}.txt").read_text().strip()
            # piper-sample-generator cycles the phrase list per sample
            rows.append(f"{wav.name}\t{phrases[i % len(phrases)]}\t{text}")
            print(f"[asr] {wav.name}: {phrases[i % len(phrases)]!r} -> {text!r}")
    out.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
