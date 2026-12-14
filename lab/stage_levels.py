"""Room level at every XMOS tap point (silent: just listens). Restores the factory stages."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labclient import Lab, save_wav  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lab_levels")
OUT.mkdir(parents=True, exist_ok=True)
lab = Lab()
print(lab.start())
try:
    for name, code in [("aec", 1), ("ic", 2), ("ns", 3), ("agc", 4)]:
        print(lab.stage(code, code))
        time.sleep(0.8)  # settle
        lab._chunks.clear()
        time.sleep(3.0)
        a, missing = lab.audio()
        save_wav(OUT / f"room_{name}.wav", a)
        dbfs = [20 * np.log10(max(np.sqrt(np.mean(a[:, c].astype(np.float64) ** 2)), 1) / 2**31) for c in (0, 1)]
        print(f"  {name:4} ch0 {dbfs[0]:6.1f} dBFS  ch1 {dbfs[1]:6.1f} dBFS  ({len(a)/16000:.1f}s, missing {missing})")
finally:
    print(lab.stop())  # the device restores factory stages (ch0 AGC, ch1 NS) on stop
    print(lab.cmd("ping"))
