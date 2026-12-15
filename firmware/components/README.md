# Patched ESPHome components

## voice_assistant: pre-roll

**Problem.** The Voice PE only starts sending microphone audio to Home Assistant
once the pipeline has started, about 0.3–0.6 s after microWakeWord fires (more
with the wake sound on). Anything said straight after the wake word is lost:
"Hey Nabu turn on the lights" reaches speech-to-text as "the lights".

Upstream ESPHome already keeps a microphone ring buffer for "wake word audio",
but uses it only when Home Assistant asks for it, which HA does only for wake
words its server-side verifier knows (Okay Nabu, Hey Jarvis, Hey Mycroft).

**Patch.** The buffer is kept running whenever the API is connected. When a run
starts from a microWakeWord detection and HA did *not* ask for wake word audio,
the buffer is trimmed to the audio since `detection − margin` and streamed as
ordinary command audio once HA confirms the run started. Button presses and
follow-up questions replay nothing. When HA does ask for wake word audio, the
upstream path runs unchanged.

- Margin: the "Pre-roll margin" number in HA (default 800 ms, max 1000). Detection
  lands a little after the command has begun; too low clips the first word, too
  high adds the end of "Nabu" to the transcript.
- The replay is clamped to `wake_word_audio.buffer_duration` (1500 ms), so the
  ring's headroom stays free for live audio while HA starts the run.
- The device waits for HA's start response before streaming, because HA
  recreates its per-run audio queue at pipeline start.

**Provenance.** `voice_assistant/` is a copy of
`esphome/components/voice_assistant` at esphome/esphome@92723c905c72b39a60a56bfc3f110284f0a72e6c,
the commit the pinned Voice PE firmware (`a0e98ab`) pulls `api`,
`micro_wake_word` and `voice_assistant` from. `__init__.py` is unchanged;
`preroll.patch` is the full diff.

**Bumping the firmware `ref`.** Find the ESPHome commit the new Voice PE yaml
pins under `external_components`, copy `voice_assistant/` from it, and reapply
`preroll.patch` (`patch -p1 < preroll.patch` from this directory). The local copy
must come from the same commit as the `api` and `micro_wake_word` components the
package pulls, or the build may break or misbehave.
