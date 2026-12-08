# Hey Nabu: microWakeWord training pipeline

Trains a "Hey Nabu" wake word for the Voice PE (ESPHome `micro_wake_word`, manifest v2) using only
upstream's own code, [OHF-Voice/micro-wake-word](https://github.com/OHF-Voice/micro-wake-word)
(the project behind the stock Okay Nabu model). The stages follow its
`notebooks/basic_training_notebook.ipynb`.

| Pin | Value |
|---|---|
| OHF-Voice/micro-wake-word | `4665173cd35f1cff9a61e06fc427f124766c488e` (main, 2026-07-06, "Pin dependencies (#98)") |
| rhasspy/piper-sample-generator | `2971426a55072f7d22fec416ca7800df8bd23207` (master, v3.2.0, 2026-03-12) |
| Generator checkpoint | `en_US-libritts_r-medium.pt` from piper-sample-generator release v2.0.0 (the notebook's URL) |
| kahrendt/microwakeword (HF, negative features) | `0da95f94302ca2f4aae3b18fc6560fa6d2bba3d1` |
| davidscripka/MIT_environmental_impulse_responses (HF) | `b824a1ef2821f112fda0b9cb26e4278c62b425bb` |
| agkphysics/AudioSet (HF) | `5a2fa42a1506470d275a47ff8e1fdac5b364e6ef` (last revision with `data/bal_train09.tar`) |
| mchl914/fma_xsmall (HF) | `bfef24fd1e1334e4631b917c98e0dbc3dd653ab2` |
| Python / uv | 3.10 (the notebook asks for 3.10) / 0.13.13 via `mise.toml` |
| Python packages | `requirements/{mww,psg}.lock.txt` (`uv pip compile` output), two venvs |
| ESPHome (verify only) | `pipx:esphome@2026.11.0` |

Downloads are checksummed in `<data>/downloads/SHA256SUMS`; source tarballs in `<data>/src/SOURCES.sha256`.

The upstream notebook warns: "This notebook will produce a model, but it will most likely not be
usable!" Expect to iterate on sample counts, weights and steps.

## Layout

- Scripts and config live here (`training/`). Data lives outside the repo, by default in
  `~/Projects/oss_projects/ha-voice-preview-training/` (`HEY_NABU_DATA` overrides it):
  - `downloads/<name>/`: raw downloads, one directory each. Nothing is executed from them.
  - `src/`: pinned upstream source tarballs. `venv/{mww,psg}`: the two virtual environments.
  - `augmentation/`: 16 kHz RIR, AudioSet and FMA corpora. `negative_datasets/`: unzipped upstream features.
  - `runs/<full|smoke>/`: generated clips, features, `trained/` (checkpoints, upstream tflite exports), `export/`, logs.
  - `user/positive/`, `user/negative/`: your recordings (see below).

## Run it

```bash
training/train_hey_nabu.sh all                 # full run
training/train_hey_nabu.sh --smoke all         # tiny end-to-end check
training/train_hey_nabu.sh features train export verify   # any subset of stages, in order
```

| Stage | What it does |
|---|---|
| `setup` | Fetch the pinned upstream tarballs, install Python and uv with mise, then `uv pip sync` both lock files |
| `download` | Fetch every dataset and model the notebook uses, at pinned revisions (~7 GB) |
| `generate` | Run piper-sample-generator to make positives and near-miss negatives. Prints espeak phonemes for each phrase and transcribes 8 clips with `mlx_whisper` if it's installed |
| `augment` | Build the RIR, AudioSet and FMA 16 kHz corpora, unzip the negative features, write 3 augmented preview clips |
| `features` | Write augmented spectrogram mmaps for the generated sets and your recordings |
| `train` | Run upstream `microwakeword.model_train_eval` with the notebook's exact flags (mixednet). It trains, converts to a quantized streaming tflite and tests it |
| `export` | Plot the validation curve, choose `probability_cutoff`, measure the tensor arena, write `export/hey_nabu_own.tflite` and `hey_nabu_own.json` |
| `verify` | Run `esphome config` on a temp copy of `firmware/home-assistant-voice-hey-nabu.yaml` that points at the exported model under a temp name. No compile, no flash |

All settings are in `config/hey_nabu.yaml`. Notebook defaults are kept, and additions are marked `ADDED`.
The `profiles.smoke` section overrides the counts for the smoke run.

## Your recordings

Drop 16 kHz mono 16-bit WAVs in:

- `user/positive/`: your "Hey Nabu" takes. Vary distance, volume and speed, and record in the rooms where the device will be.
- `user/negative/`: near-miss phrases ("okay nabu", "hey buddy", ...) and room audio (TV, kitchen, talking). Long files are fine; they get cut into 3 s chunks.

Then run `train_hey_nabu.sh features train export verify`. Here's how the recordings are used:

- A deterministic `holdout_fraction` (20%) of each folder is kept out of training. It goes into
  upstream's validation and testing sets, and the export curve reports it as its own column
  (`FRR%_user_holdout`, `FA%_user_neg_holdout`).
- Training takes are oversampled twice. Each take gets N augmented copies (`positive_train_repetition`),
  and the feature set has its own upstream `sampling_weight` and `penalty_weight` (`training.features`).

With no recordings, those feature sets are skipped. The smoke run uses a generated stand-in
(`runs/smoke/user_standin/`) to exercise this path.

## Probability cutoff

`export` runs the quantized streaming model with upstream's inference code. It uses upstream's
5-slice moving average and 25-slice cooldown (`test.tflite_streaming_model_roc`) on these sets:

- ~9.7 h of real ambient audio (`dinner_party_eval` `validation_ambient`), giving false accepts per hour (FAPH)
- the generated positive, near-miss and user validation clips

It picks the lowest cutoff with FAPH <= `export.target_faph` (0.5). The whole curve goes to
`export/validation_curve.txt` and `metrics.json`.

Note: the firmware's "Hey Nabu threshold" number (restored across reboots) overrides the manifest's
cutoff. After flashing a retrained model, set that number to the exported cutoff.

Note: the ASR filter (`scripts/filter_positives.py`) is not yet a pipeline stage. Re-running `generate`
after filtering regenerates the unfiltered set; run the filter again after `generate`.

## Wall time (M3 Max, measured 2026-12-08)

| Stage | Smoke (measured) | Full run (estimate, notebook counts) |
|---|---|---|
| setup | 16 s (first run; then ~6 s) | same |
| download | ~14 min (6.6 GB at ~8 MB/s, one-off) | same, shared with smoke |
| generate | 20–28 s (195 clips + stand-ins, MPS) | ~1 min (3000 clips; 500 clips measured at 5.3 s) |
| augment | 76 s (one-off; then ~5 s) | same, shared |
| features | 10 s (~3.7k spectrograms, 184 MB) | ~3 min, ~2.6 GB (~52k spectrograms) + ~20 s per 100 user takes |
| train | 54 s (400 steps) | ~8–10 min (10000 steps at ~18 s per 500 steps with validation, measured; plus conversion and test) |
| export | 35 s (incl. TFLM arena in Docker) | ~1 min |
| verify | 20 s | same |

Disk: ~36 GB in total. Unzipped negative features are 25 GB, `downloads/` is 6.6 GB and the venvs are 2.6 GB.

## Deviations from the notebook (no upstream code is patched)

- AudioSet was converted to Parquet on 2025-10-16, so `bal_train09.tar` is fetched from revision `5a2fa42`.
- The audio decoder is datasets 3.6 (soundfile/librosa) instead of 4.x, which needs torchcodec.
  Upstream `Clips` depends on it.
- `tensorboard` is added explicitly. TF 2.21 no longer pulls it in, and upstream `train.py` writes `tf.summary` scalars.
- microwakeword is installed editable, as in the notebook (`pip install -e`). `microwakeword/audio` and `layers`
  lack `__init__.py`, so a normal install drops them.
- pymicro-features comes from PyPI (2.0.2 now ships macOS arm64 wheels), not the notebook's macOS fork.
  audio-metadata uses the same fork commit the notebook uses.
- piper-sample-generator is upstream `rhasspy` master. The notebook's macOS branch (`kahrendt/mps-support`, 2024) was merged
  upstream as v3.1.0. Its `piper_train/` (needed to unpickle the generator) isn't packaged, so it goes on `PYTHONPATH`.
- No tensorflow-metal. Upstream `model_train_eval.py` hides the GPU on Apple Silicon ("slower than just using the CPU").
- Added a `validation_streaming/` split (validation clips without `slide_frames` copies) for the export curve. Upstream's loader ignores it.
