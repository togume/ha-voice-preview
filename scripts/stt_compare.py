"""Transcribe WAV files with a sherpa-onnx Parakeet model, the same engine and
model files Home Assistant's Whisper app uses for Parakeet.

Usage (see scripts/make_test_audio.sh to create the WAVs and fetch models):
    uv run --no-project --with sherpa-onnx --with numpy python -I \
        scripts/stt_compare.py stt-test/models/<model-dir> stt-test/audio/*.wav

WAVs must be 16 kHz, 16-bit, mono. Uses 2 threads to roughly match a small
Home Assistant VM.
"""

import sys
import time
import wave

import numpy as np
import sherpa_onnx


def main() -> None:
    model_dir, *wavs = sys.argv[1:]
    t0 = time.time()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{model_dir}/encoder.int8.onnx",
        decoder=f"{model_dir}/decoder.int8.onnx",
        joiner=f"{model_dir}/joiner.int8.onnx",
        tokens=f"{model_dir}/tokens.txt",
        model_type="nemo_transducer",
        num_threads=2,
    )
    print(f"{model_dir.rstrip('/').split('/')[-1]}: loaded in {time.time() - t0:.1f}s")
    for path in wavs:
        with wave.open(path) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        samples = audio.astype(np.float32) / 32768
        stream = rec.create_stream()
        stream.accept_waveform(16000, samples)
        t = time.time()
        rec.decode_stream(stream)
        name = path.split("/")[-1]
        print(f"  {name:12} {len(samples) / 16000:4.1f}s audio  {time.time() - t:4.2f}s  -> {stream.result.text}")


if __name__ == "__main__":
    main()
