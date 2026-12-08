"""Record wake word training clips on this Mac.

Run:
  uv run --no-project --with sounddevice --with numpy python training/record_samples.py

Each take: a prompt on screen, a short beep, then 2.0 s of recording.
Clips are saved as 16 kHz mono 16-bit WAV under
  $HEY_NABU_DATA/user/positive/   ("Hey Nabu" takes)
  $HEY_NABU_DATA/user/negative/   (near-misses and room audio)
Uses the "MacBook Pro Microphone" by default (a room mic, closer to how the
Voice PE hears you than a headset or lapel mic). Override with HN_MIC="<name part>".
Re-running adds more clips (numbering continues). Ctrl-C stops any time;
everything recorded so far is kept. Type r + Enter after a take to redo it.
"""
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

RATE = 16000
CLIP_S = 2.0
ROOT = Path(__file__).resolve().parents[1]
# Data lives outside the repo (next to it), matching the training pipeline.
DATA = Path(os.environ.get("HEY_NABU_DATA", Path.home() / "Projects/oss_projects/ha-voice-preview-training")) / "user"

# (folder, label, takes, instruction)
POSITIVE = [
    ("positive", "normal", 15, 'Say "Hey Nabu" normally, from where you usually sit or stand.'),
    ("positive", "far", 15, 'Step back 3-4 m (across the room) and say "Hey Nabu" at normal volume.'),
    ("positive", "quiet", 10, 'Say "Hey Nabu" quietly, like when someone is asleep.'),
    ("positive", "fast", 10, 'Say "Hey Nabu" quickly and casually, as if mid-thought.'),
    ("positive", "loud", 5, 'Say "Hey Nabu" loudly, as if from another room.'),
    ("positive", "command", 10, 'Say "Hey Nabu" followed straight away by a command ("Hey Nabu turn on the lights").'),
    ("positive", "other_person", 15, 'If someone else is around, have THEM say "Hey Nabu" (skip with s + Enter).'),
]
NEGATIVE = [
    ("negative", "okay_nabu", 5, 'Say "Okay Nabu".'),
    ("negative", "hey_buddy", 5, 'Say "Hey buddy".'),
    ("negative", "nabu", 5, 'Say just "Nabu".'),
    ("negative", "hey_now", 5, 'Say "Hey now" or "Hey, how are you".'),
    ("negative", "speech", 10, "Say any ordinary sentence that is NOT the wake word."),
    ("negative", "room", 10, "Stay silent; let the room (TV, music, fan) be heard."),
]


MIC = os.environ.get("HN_MIC", "MacBook Pro Microphone")


def pick_mic():
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and MIC.lower() in d["name"].lower():
            sd.default.device = (i, sd.default.device[1])
            return d["name"]
    sys.exit(f'No input device matching "{MIC}". Set HN_MIC to part of a device name.')


def beep():
    t = np.arange(int(RATE * 0.12)) / RATE
    sd.play((0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), RATE)
    sd.wait()


def record():
    audio = sd.rec(int(RATE * CLIP_S), samplerate=RATE, channels=1, dtype="int16")
    sd.wait()
    return audio[:, 0]


def save(folder, label, audio):
    d = DATA / folder
    d.mkdir(parents=True, exist_ok=True)
    # Next free index (not the count), so deleting a bad take never overwrites another
    taken = [int(p.stem.rsplit("_", 1)[1]) for p in d.glob(f"{label}_*.wav") if p.stem.rsplit("_", 1)[1].isdigit()]
    n = max(taken, default=-1) + 1
    path = d / f"{label}_{n:03d}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.tobytes())
    return path


def run(sets):
    for folder, label, takes, instruction in sets:
        print(f"\n=== {label} ({folder}): {takes} takes\n{instruction}")
        if input("Enter to start, s to skip: ").strip().lower() == "s":
            continue
        i = 0
        while i < takes:
            print(f"  take {i + 1}/{takes} ...", end=" ", flush=True)
            time.sleep(0.6)
            beep()
            audio = record()
            peak = int(np.abs(audio).max())
            flag = "  (very quiet, check the mic)" if peak < 600 and label != "room" else ""
            ans = input(f"peak {peak}{flag}. Enter = keep, r = redo: ").strip().lower()
            if ans == "r":
                continue
            save(folder, label, audio)
            i += 1


def main():
    print(f"Recording from: {pick_mic()}  ->  {DATA}")
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "positive"):
        run(POSITIVE)
    if which in ("all", "negative"):
        run(NEGATIVE)
    for f in ("positive", "negative"):
        print(f"{f}: {len(list((DATA / f).glob('*.wav')))} clips")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped; recorded clips are kept.")
