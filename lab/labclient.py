"""Host side of the Voice PE audio lab (firmware/components/audio_lab).

Talks to the device over UDP: authenticates with the token from firmware/secrets.yaml,
switches XMOS pipeline stages, receives the raw 2-channel stream and wake word events.

    python lab/labclient.py ping
    python lab/labclient.py stage 2 3          # ch0=IC, ch1=NS
    python lab/labclient.py record 5 out.wav   # 5 s, writes out.wav (2-ch 32-bit) + prints events
"""

import os
import re
import socket
import struct
import sys
import threading
import time
import wave
from pathlib import Path

DEVICE = os.environ.get("HN_DEVICE", "192.168.0.101")
CTRL_PORT = 6060
STAGES = {"none": 0, "aec": 1, "ic": 2, "ns": 3, "agc": 4}
SECRETS = Path(__file__).resolve().parent.parent / "firmware" / "secrets.yaml"


def load_token():
    m = re.search(r'^audio_lab_token:\s*"?([0-9A-Za-z]+)"?', SECRETS.read_text(), re.M)
    if not m:
        raise SystemExit(f"audio_lab_token not found in {SECRETS}")
    return m.group(1)


class Lab:
    def __init__(self, device=DEVICE):
        self.addr = (device, CTRL_PORT)
        self.token = load_token()
        self.ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctrl.settimeout(2.0)
        self.data = None
        self.events = []
        self._stop = threading.Event()
        self._chunks = {}
        self._thread = None
        self._pinger = None

    def cmd(self, text, retries=3):
        for _ in range(retries):
            self.ctrl.sendto(f"{self.token} {text}".encode(), self.addr)
            try:
                while True:
                    msg, _ = self.ctrl.recvfrom(2048)
                    if msg.startswith(b"HNOK "):
                        return msg[5:].decode()
            except socket.timeout:
                continue
        raise TimeoutError(f"no reply to {text!r} from {self.addr[0]}")

    def stage(self, ch0, ch1):
        s0 = STAGES.get(str(ch0), ch0)
        s1 = STAGES.get(str(ch1), ch1)
        return self.cmd(f"stage {int(s0)} {int(s1)}")

    def start(self):
        self.data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.data.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.data.bind(("0.0.0.0", 0))
        self.data.settimeout(0.5)
        port = self.data.getsockname()[1]
        self._chunks, self.events = {}, []
        self._stop.clear()
        self._thread = threading.Thread(target=self._rx, daemon=True)
        self._thread.start()
        reply = self.cmd(f"start {port}")
        if reply != "started":
            self._stop.set()
            self._thread.join()
            self.data.close()
            raise RuntimeError(f"device refused to start: {reply}")
        self._pinger = threading.Thread(target=self._ping_loop, daemon=True)
        self._pinger.start()
        return reply

    def _ping_loop(self):
        while not self._stop.wait(5):
            try:
                self.cmd("ping", retries=1)
            except TimeoutError:
                pass

    def _rx(self):
        while not self._stop.is_set():
            try:
                pkt, _ = self.data.recvfrom(4096)
            except socket.timeout:
                continue
            if pkt[:4] == b"HNAU":
                (seq,) = struct.unpack("<I", pkt[4:8])
                self._chunks[seq] = pkt[8:]
            elif pkt[:4] == b"HNEV":
                self.events.append((time.time(), pkt.decode(errors="replace")))

    def stop(self):
        reply = self.cmd("ping")
        self.cmd("stop")
        self._stop.set()
        self._thread.join()
        self._pinger.join()
        self.data.close()
        return reply

    def audio(self):
        """(frames int32 array [n, 2], missing_packets) in arrival order by sequence number."""
        import numpy as np

        if not self._chunks:
            return np.zeros((0, 2), np.int32), 0
        chunks = dict(self._chunks)
        first, last = min(chunks), max(chunks)
        missing = 0
        parts = []
        for s in range(first, last + 1):
            c = chunks.get(s)
            if c is None:
                missing += 1
                c = b"\0" * 1400
            parts.append(c)
        raw = b"".join(parts)
        a = np.frombuffer(raw[: len(raw) // 8 * 8], dtype="<i4").reshape(-1, 2)
        return a, missing


def save_wav(path, frames):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(4)
        w.setframerate(16000)
        w.writeframes(frames.astype("<i4").tobytes())


def main():
    lab = Lab()
    if len(sys.argv) < 2 or sys.argv[1] == "ping":
        print(lab.cmd("ping"))
    elif sys.argv[1] == "stage":
        print(lab.stage(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "record":
        import numpy as np

        secs = float(sys.argv[2])
        out = sys.argv[3] if len(sys.argv) > 3 else "lab_record.wav"
        print(lab.start())
        time.sleep(secs)
        print(lab.stop())
        a, missing = lab.audio()
        save_wav(out, a)
        dur = len(a) / 16000
        for ch in (0, 1):
            x = a[:, ch].astype(np.float64)
            rms = np.sqrt(np.mean(x**2)) if len(x) else 0
            peak = np.abs(x).max() if len(x) else 0
            print(f"ch{ch}: rms {20*np.log10(max(rms,1)/2**31):.1f} dBFS, peak {20*np.log10(max(peak,1)/2**31):.1f} dBFS")
        print(f"{dur:.2f}s received ({dur/secs*100:.0f}% of wall time), missing packets {missing}, events {len(lab.events)}")
        for _, e in lab.events:
            print("  ", e)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
