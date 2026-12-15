"""Score a lab/bench.py session: per XMOS tap (and the Mac mic as a reference), how well
the Hey Nabu model and Parakeet v2 do on identical played clips.

    <training venv>/bin/python lab/analyze.py <session> --part wake   # needs microwakeword (TF)
    uv run --with sherpa-onnx --with numpy python lab/analyze.py <session> --part stt
    python lab/analyze.py <session> --part report

Each part writes JSON into the session; "report" prints the table and writes report.md.
"""

import argparse
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

SR = 16000
DATA = Path("/Users/togume/Projects/oss_projects/ha-voice-preview-training")
MODEL = Path(__file__).resolve().parent.parent / "firmware" / "models" / "hey_nabu_own.tflite"
STT_MODEL = DATA / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
CUTOFF = 0.9
DEV_GAINS = [1, 4, 16, 64, 256]   # applied like the firmware: before truncating 32-bit to 16-bit
MAC_GAINS = [1, 2, 4, 8]


def read_wav(path):
    with wave.open(str(path)) as w:
        ch, sw = w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dt = {2: "<i2", 4: "<i4"}[sw]
    return np.frombuffer(raw, dtype=dt).reshape(-1, ch)


def sources(pass_dir):
    """name -> (int array, kind) for the two device taps and the Mac mic."""
    meta = json.loads((pass_dir / "meta.json").read_text())
    dev = read_wav(pass_dir / "device.wav")
    mac = read_wav(pass_dir / "mac.wav")[:, 0]
    return meta, {
        f"dev_ch0_{meta['ch0']}": (dev[:, 0], "dev", meta["dev_t0"]),
        f"dev_ch1_{meta['ch1']}": (dev[:, 1], "dev", meta["dev_t0"]),
        "mac": (mac, "mac", meta["mac_t0"]),
    }


def to_int16(x, kind, gain):
    if kind == "dev":
        y = (x.astype(np.int64) * gain) >> 16
    else:
        y = x.astype(np.int64) * gain
    return np.clip(y, -32768, 32767).astype(np.int16)


def align(src, kind, t0, item):
    """Sample index where the clip starts in src: expected from timestamps, refined by
    cross-correlation of the envelopes within +-0.8 s."""
    stim = read_wav(item["path"])[:, 0].astype(np.float64)
    exp = int((item["t_play"] - t0) * SR)
    lo, hi = max(0, exp - int(0.8 * SR)), min(len(src), exp + int(1.6 * SR) + len(stim))
    seg = src[lo:hi].astype(np.float64)
    if len(seg) < len(stim) + 10:
        return None, stim
    env = lambda v: np.convolve(np.abs(v), np.ones(160) / 160, "same")[::40]  # 400 Hz envelope
    a, b = env(seg), env(stim)
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    c = np.correlate(a, b, "valid")
    return lo + int(np.argmax(c)) * 40, stim


def clips(pass_dir):
    meta, srcs = sources(pass_dir)
    for i, it in enumerate(meta["played"]):
        for name, (x, kind, t0) in srcs.items():
            start, stim = align(x, kind, t0, it)
            if start is None:
                continue
            pre = x[max(0, start - int(0.5 * SR)):start]
            seg = x[max(0, start - int(0.5 * SR)):start + len(stim) + int(0.7 * SR)]
            yield i, it, name, kind, seg, pre, len(stim)


def part_wake(session):
    sys.path.insert(0, str(DATA / "src" / "micro-wake-word"))
    from microwakeword.inference import Model
    from numpy.lib.stride_tricks import sliding_window_view

    m = Model(str(MODEL))
    out = {}
    for pass_dir in sorted(session.glob("pass_*")):
        rows = []
        for i, it, name, kind, seg, pre, n in clips(pass_dir):
            if it["kind"] == "command":
                continue
            scores = {}
            for g in (DEV_GAINS if kind == "dev" else MAC_GAINS):
                a = to_int16(seg, kind, g)
                tail = np.zeros(int(0.6 * SR), np.int16)
                p = np.asarray(m.predict_clip(np.concatenate([a, tail]), step_ms=10))
                scores[g] = float(sliding_window_view(p, 5).mean(-1).max()) if len(p) >= 5 else 0.0
            speech = seg[len(pre):len(pre) + n].astype(np.float64)
            snr = 20 * np.log10((np.sqrt(np.mean(speech**2)) + 1) / (np.sqrt(np.mean(pre.astype(np.float64)**2)) + 1))
            rows.append({"i": i, "kind": it["kind"], "label": it.get("label"), "source": name, "scores": scores, "snr": snr})
        out[pass_dir.name] = rows
        print(pass_dir.name, len(rows), "wake rows")
    (session / "wake.json").write_text(json.dumps(out, indent=1))


def words(t):
    t = t.lower().replace("%", " percent").replace("per cent", "percent")
    t = re.sub(r"\b50\b", "fifty", re.sub(r"\b20\b", "twenty", t))
    return re.findall(r"[a-z']+", t)


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def part_stt(session):
    import sherpa_onnx

    m = STT_MODEL
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(m / "encoder.int8.onnx"), decoder=str(m / "decoder.int8.onnx"), joiner=str(m / "joiner.int8.onnx"),
        tokens=str(m / "tokens.txt"), num_threads=4, model_type="nemo_transducer")
    out = {}
    for pass_dir in sorted(session.glob("pass_*")):
        rows = []
        for i, it, name, kind, seg, pre, n in clips(pass_dir):
            if it["kind"] != "command":
                continue
            x = seg.astype(np.float64)
            x = x / (np.abs(x).max() + 1e-9) * 0.7  # level-independent: an ideal fixed gain per clip
            s = rec.create_stream()
            s.accept_waveform(SR, x.astype(np.float32))
            rec.decode_stream(s)
            hyp = s.result.text.strip()
            rows.append({"i": i, "source": name, "ref": it["text"], "hyp": hyp, "wer": wer(it["text"], hyp)})
        out[pass_dir.name] = rows
        print(pass_dir.name, len(rows), "stt rows")
    (session / "stt.json").write_text(json.dumps(out, indent=1))


def part_report(session):
    wake = json.loads((session / "wake.json").read_text()) if (session / "wake.json").exists() else {}
    stt = json.loads((session / "stt.json").read_text()) if (session / "stt.json").exists() else {}
    lines = [f"# Lab session {session.name}", ""]
    s = json.loads((session / "session.json").read_text())
    lines += [f"label: {s.get('label')}  passes: {s['passes']}  started: {s['started']}", ""]
    lines += ["| pass | source | wake hit@0.9 (best gain) | near-miss false@0.9 | median SNR dB | STT WER | on-device detections (pos/near-miss) |",
              "|---|---|---|---|---|---|---|"]
    for p in sorted(set(wake) | set(stt)):
        meta = json.loads((session / p / "meta.json").read_text())
        ev = on_device(meta)
        srcs = sorted({r["source"] for r in wake.get(p, [])} | {r["source"] for r in stt.get(p, [])})
        for src in srcs:
            wr = [r for r in wake.get(p, []) if r["source"] == src]
            pos = [r for r in wr if r["kind"] == "wake"]
            neg = [r for r in wr if r["kind"] == "nearmiss"]
            best = None
            if pos:
                gains = pos[0]["scores"].keys()
                best = max(gains, key=lambda g: (np.mean([r["scores"][g] >= CUTOFF for r in pos])
                                                 - np.mean([r["scores"][g] >= CUTOFF for r in neg] or [0])))
            hit = f"{np.mean([r['scores'][best] >= CUTOFF for r in pos])*100:.0f}% (g{best})" if pos else "-"
            fa = f"{np.sum([r['scores'][best] >= CUTOFF for r in neg])}/{len(neg)}" if neg else "-"
            snr = f"{np.median([r['snr'] for r in wr]):.1f}" if wr else "-"
            sr = [r for r in stt.get(p, []) if r["source"] == src]
            w = f"{np.mean([r['wer'] for r in sr])*100:.0f}%" if sr else "-"
            dev = f"{ev[0]}/{ev[1]}" if src.startswith("dev_ch1") else ""
            shown = "mac (beside the speaker: playback check only, not a mic comparison)" if src == "mac" else src
            lines.append(f"| {p} | {shown} | {hit} | {fa} | {snr} | {w} | {dev} |")
    lines += ["", "STT errors (first 12):"]
    for p, rows in stt.items():
        for r in [r for r in rows if r["wer"] > 0][:12]:
            lines.append(f"- {p} {r['source']}: \"{r['hyp']}\" (ref \"{r['ref']}\")")
    text = "\n".join(lines)
    (session / "report.md").write_text(text)
    print(text)


def on_device(meta):
    """Detections the firmware itself reported (it listens on ch1), matched to the clip playing."""
    pos = neg = 0
    for t, e in meta["events"]:
        if " hey_nabu " not in f" {e} ":
            continue
        hit = next((it for it in meta["played"] if it["t_play"] <= t <= it["t_play"] + it["dur"] + 1.5), None)
        if hit and hit["kind"] == "wake":
            pos += 1
        elif hit and hit["kind"] == "nearmiss":
            neg += 1
    return pos, neg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--part", choices=["wake", "stt", "report"], required=True)
    a = ap.parse_args()
    {"wake": part_wake, "stt": part_stt, "report": part_report}[a.part](Path(a.session))
