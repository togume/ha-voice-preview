# ha-voice-preview

Notes, firmware and test scripts from tinkering with the
[Home Assistant Voice Preview Edition](https://www.home-assistant.io/voice-pe/)
(Voice PE). The goal is a voice assistant that feels better than the cloud ones
while doing as much as possible locally.

Current stack:

```
"Hey Nabu"  →  Parakeet Ultra (local STT)  →  Claude Haiku 5.5  →  Piper (local TTS)
 on-device       HA Whisper app, sherpa-onnx     via Anthropic         HA Piper app
 microWakeWord                                   integration, local
                                                 intents handled first
```

## What's here

| Path | What it is |
|---|---|
| [`firmware/home-assistant-voice-hey-nabu.yaml`](firmware/home-assistant-voice-hey-nabu.yaml) | Official Voice PE firmware plus a **"Hey Nabu"** wake word |
| [`firmware/models/`](firmware/models/) | The Hey Nabu microWakeWord model (community-trained, MIT) |
| [`scripts/make_test_audio.sh`](scripts/make_test_audio.sh) | Makes English, Spanish and code-switched test clips and fetches Parakeet models |
| [`scripts/stt_compare.py`](scripts/stt_compare.py) | Transcribes those clips with any sherpa-onnx Parakeet model |

## "Hey Nabu" firmware

The Voice PE only ships Okay Nabu, Hey Jarvis and Hey Mycroft, and wake word
detection runs on the device, so a new wake word means custom firmware.
This config pulls the official factory firmware (pinned to a commit) and appends
one extra model. Same device name and API encryption behaviour, so Home
Assistant keeps its existing connection.

```bash
mise use pipx:esphome@2026.11.0          # or: pip install esphome==2026.11.0
esphome compile firmware/home-assistant-voice-hey-nabu.yaml
esphome upload  firmware/home-assistant-voice-hey-nabu.yaml --device <device-ip>
```

Then pick **Hey Nabu** in Home Assistant under the device's *Wake word* select.

Things to know:

- **Updates.** HA will offer the official firmware as an update. Installing it
  reverts to stock and drops Hey Nabu (handy as an undo). Skip it and rebuild
  when you want new upstream features: bump `ref` in the YAML.
- **No tuning.** The *Wake word sensitivity* select only adjusts the three stock
  models, and HA 2026.12's server-side wake word verification doesn't cover
  custom words. The model has no published false-accept numbers.
- **Undo.** Reinstall stock firmware from the
  [official installer](https://esphome.github.io/home-assistant-voice-pe/).

## Speech-to-text: Parakeet Ultra

Home Assistant's official Whisper app already runs NVIDIA Parakeet TDT 0.6B
**v2** (English) through sherpa-onnx when its model is `auto`. It can also
download any other sherpa-onnx model, which is how to run
[Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra), Moondream's
post-trained Parakeet v3. In the Whisper app's configuration:

```yaml
model: custom
custom_model: sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8
custom_model_type: sherpa
stt_library: sherpa
sherpa_streaming: false
```

On the sherpa path the app doesn't pass the pipeline language to the model, so
Ultra picks the language from the audio itself.

### Quick comparison (2026-12-07)

Six synthetic clips (macOS voices, clean audio), sherpa-onnx int8, 2 threads.
Reproduce with `scripts/make_test_audio.sh` and `scripts/stt_compare.py`.

| Clip | v2 | v3 | Ultra |
|---|---|---|---|
| English command | ✅ | ✅ | ✅ |
| Spanish command | ❌ "A paga… officina" | ✅ | ✅ |
| "Oye, turn off the kitchen lights y pon música en la sala, please" | ❌ | ~ "in la sala" | ✅ |
| "¿Me puedes decir what's the weather… mañana por la tarde?" | ❌ | ✅ | ✅ |
| English voice + Spanish voice spliced | ❌ "personas" for "persianas" | ✅ | ✅ |
| "…remind me to call mi mamá" (US voice) | ~ | ~ | ~ |

All three took 0.15–0.18 s per clip on an Apple Silicon Mac. On a 2 vCPU Home
Assistant VM (Whisper app 3.7.1), Ultra transcribes a 3–4.5 s command in about
0.3–0.4 s end to end.

On clean English benchmarks Ultra roughly ties v2 (LibriSpeech test-clean WER
1.80 vs 1.69 in [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s
measurements); its gains are in other languages, noise and long audio.

## Credits

- Voice PE firmware: [esphome/home-assistant-voice-pe](https://github.com/esphome/home-assistant-voice-pe)
- Hey Nabu model: trained by Tater Totterson, from
  [TaterTotterson/Tater-Wake-Words](https://github.com/TaterTotterson/Tater-Wake-Words)
  (MIT, see [`firmware/models/LICENSE-hey_nabu.txt`](firmware/models/LICENSE-hey_nabu.txt)).
  This project is independent and not affiliated with or endorsed by Tater.
- Parakeet models: NVIDIA; Parakeet Ultra by Moondream; sherpa-onnx builds by
  [k2-fsa](https://github.com/k2-fsa/sherpa-onnx).

## License

MIT for the files in this repo, except third-party files noted above, which keep
their own licenses.
