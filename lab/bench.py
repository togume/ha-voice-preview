"""Unattended Voice PE benchmark: play clips from the Mac, record the Voice PE (2 XMOS taps)
and the Mac microphone at the same time, for each pass of XMOS tap settings.

    python lab/bench.py <session_dir> [--label ac_on] [--passes agc:ns,ic:aec] [--quick]

The Mac stands in for the person talking. Its own mic sits next to its speaker, so it is a
playback check only, never a fair mic comparison: every result that matters compares the
Voice PE's taps with each other. Plays the household's own wake word recordings (positives
and near-misses) and macOS-voice commands with known text. The device runs in audio-lab mode, so nothing reaches Home
Assistant as a real command. Analysis is separate: lab/analyze.py <session_dir>.
"""

import argparse
import json
import random
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labclient import Lab, STAGES, save_wav  # noqa: E402

DATA = Path("/Users/togume/Projects/oss_projects/ha-voice-preview-training")
STIM = DATA / "lab_stimuli"
MAC_MIC = "MacBook Pro Microphone"
GAP_S = 1.8
VOLUME = 1.0  # afplay volume; --volume 0 for a silent dry run

COMMANDS = [
    "Turn on the lights in the office.",
    "Turn off the lights in the office.",
    "Set the kitchen lights to fifty percent.",
    "Turn off all the lights downstairs.",
    "What's the temperature in the living room?",
    "Open the blinds in the master bedroom.",
    "Close the blinds in the office.",
    "Turn on the fan in the guest room.",
    "Is the front door locked?",
    "Dim the family room lights to twenty percent.",
    "Turn off the lights in the pool room.",
    "What's the weather like tomorrow?",
]
VOICES = ["Samantha", "Daniel"]


def build_stimuli(rng, quick):
    """Make the TTS commands once; pick a deterministic subset of the user's clips."""
    (STIM / "tts").mkdir(parents=True, exist_ok=True)
    items = []
    for v in VOICES:
        for i, text in enumerate(COMMANDS):
            out = STIM / "tts" / f"{v.lower()}_{i:02d}.wav"
            if not out.exists():
                subprocess.run(["say", "-v", v, "-o", str(out), "--file-format=WAVE", "--data-format=LEI16@16000", text],
                               check=True)
            items.append({"kind": "command", "path": str(out), "text": text, "voice": v})
    pos = sorted((DATA / "user" / "positive").glob("*.wav"))
    neg = sorted(p for p in (DATA / "user" / "negative").glob("*.wav") if not p.name.startswith("room_"))
    n_pos, n_neg, n_cmd = (12, 8, 8) if quick else (30, 20, len(items))
    items = rng.sample(items, n_cmd)
    items += [{"kind": "wake", "path": str(p), "label": p.name.rsplit("_", 1)[0]} for p in rng.sample(pos, min(n_pos, len(pos)))]
    items += [{"kind": "nearmiss", "path": str(p), "label": p.name.rsplit("_", 1)[0]} for p in rng.sample(neg, min(n_neg, len(neg)))]
    rng.shuffle(items)
    return items


def wav_seconds(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


class MacRecorder:
    def __init__(self):
        dev = next((i for i, d in enumerate(sd.query_devices()) if MAC_MIC in d["name"] and d["max_input_channels"] > 0), None)
        if dev is None:
            raise SystemExit(f"{MAC_MIC!r} not found (is the lid open?)")
        self.frames, self.t0 = [], None
        self.stream = sd.InputStream(device=dev, samplerate=16000, channels=1, dtype="int16", callback=self._cb)

    def _cb(self, data, n, t, status):
        if self.t0 is None:
            self.t0 = time.time() - n / 16000
        self.frames.append(data.copy())

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()
        return np.concatenate(self.frames)[:, 0] if self.frames else np.zeros(0, np.int16)


def run_pass(lab, items, ch0, ch1, out):
    print(f"== pass ch0={ch0} ch1={ch1}")
    mac = MacRecorder()
    lab.start()
    mac.start()
    # wall-clock time of the device stream's first sample: first packet arrival minus its own length
    while not lab._chunks:
        time.sleep(0.005)
    dev_t0 = time.time() - 1400 / 8 / 16000
    # stages can only change while streaming (the device restores factory stages when the stream ends)
    reply = lab.stage(STAGES[ch0], STAGES[ch1])
    if f"ch0={ch0} ch1={ch1}" not in reply:
        raise SystemExit(f"stage change failed: {reply}")
    time.sleep(3.0)  # XMOS settles; room noise lead-in
    played = []
    for k, it in enumerate(items):
        t = time.time()
        subprocess.run(["afplay", "-v", str(VOLUME), it["path"]], check=True)
        played.append({**it, "t_play": t, "dur": wav_seconds(it["path"])})
        if k % 10 == 0:
            print(f"   {k+1}/{len(items)}")
        time.sleep(GAP_S)
    time.sleep(1.0)
    mac_audio = mac.stop()
    pong = lab.stop()
    dev_audio, missing = lab.audio()

    save_wav(out / "device.wav", dev_audio)
    with wave.open(str(out / "mac.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(mac_audio.astype("<i2").tobytes())
    meta = {"ch0": ch0, "ch1": ch1, "dev_t0": dev_t0, "mac_t0": mac.t0, "missing_packets": missing,
            "final_pong": pong, "events": lab.events, "played": played}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"   device {len(dev_audio)/16000:.0f}s (missing packets {missing}), mac {len(mac_audio)/16000:.0f}s, events {len(lab.events)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--label", default="")
    ap.add_argument("--passes", default="agc:ns,ic:aec", help="comma list of ch0:ch1 taps (aec, ic, ns, agc)")
    ap.add_argument("--quick", action="store_true", help="28 clips instead of ~74")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--volume", type=float, default=1.0, help="afplay volume (0 = silent dry run)")
    a = ap.parse_args()
    global VOLUME
    VOLUME = a.volume

    session = Path(a.session)
    session.mkdir(parents=True, exist_ok=True)
    items = build_stimuli(random.Random(a.seed), a.quick)
    (session / "session.json").write_text(json.dumps({"label": a.label, "passes": a.passes, "seed": a.seed,
                                                      "quick": a.quick, "started": time.ctime()}, indent=1))
    lab = Lab()
    try:
        for p in a.passes.split(","):
            ch0, ch1 = p.split(":")
            d = session / f"pass_{ch0}_{ch1}"
            d.mkdir(exist_ok=True)
            run_pass(lab, items, ch0, ch1, d)
    finally:
        try:
            lab.cmd("stop")  # idempotent; the device restores factory stages and the voice assistant
            print(lab.cmd("ping"), "(after stop)")
        except Exception as e:  # noqa: BLE001
            print("could not reach the device to stop; it stops by itself 20 s after the last ping:", e)


if __name__ == "__main__":
    main()
