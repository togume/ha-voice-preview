"""Audio lab: stream the raw XMOS output to a host over UDP, switch XMOS pipeline
stages live, and report microWakeWord detections instead of acting on them.

For unattended benchmarking only. Off until a host sends a token-authenticated
"start"; stops by itself when the host stops pinging. While streaming, the voice
assistant is inhibited so test clips never trigger real commands.
"""

import esphome.codegen as cg
import esphome.config_validation as cv
from esphome.const import CONF_ID, CONF_MICROPHONE, CONF_PORT

DEPENDENCIES = ["microphone", "micro_wake_word", "voice_assistant", "voice_kit", "socket"]
CODEOWNERS = []

CONF_TOKEN = "token"
CONF_VOICE_KIT = "voice_kit"
CONF_MICRO_WAKE_WORD = "micro_wake_word"
CONF_VOICE_ASSISTANT = "voice_assistant"

audio_lab_ns = cg.esphome_ns.namespace("audio_lab")
AudioLab = audio_lab_ns.class_("AudioLab", cg.Component)

microphone_ns = cg.esphome_ns.namespace("microphone")
Microphone = microphone_ns.class_("Microphone")
voice_kit_ns = cg.esphome_ns.namespace("voice_kit")
VoiceKit = voice_kit_ns.class_("VoiceKit")
micro_wake_word_ns = cg.esphome_ns.namespace("micro_wake_word")
MicroWakeWord = micro_wake_word_ns.class_("MicroWakeWord")
voice_assistant_ns = cg.esphome_ns.namespace("voice_assistant")
VoiceAssistant = voice_assistant_ns.class_("VoiceAssistant")

CONFIG_SCHEMA = cv.Schema(
    {
        cv.GenerateID(): cv.declare_id(AudioLab),
        cv.Required(CONF_MICROPHONE): cv.use_id(Microphone),
        cv.Required(CONF_VOICE_KIT): cv.use_id(VoiceKit),
        cv.Required(CONF_MICRO_WAKE_WORD): cv.use_id(MicroWakeWord),
        cv.Required(CONF_VOICE_ASSISTANT): cv.use_id(VoiceAssistant),
        cv.Optional(CONF_PORT, default=6060): cv.port,
        cv.Required(CONF_TOKEN): cv.All(cv.string_strict, cv.Length(min=16, max=64)),
    }
).extend(cv.COMPONENT_SCHEMA)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    cg.add(var.set_microphone(await cg.get_variable(config[CONF_MICROPHONE])))
    cg.add(var.set_voice_kit(await cg.get_variable(config[CONF_VOICE_KIT])))
    cg.add(var.set_micro_wake_word(await cg.get_variable(config[CONF_MICRO_WAKE_WORD])))
    cg.add(var.set_voice_assistant(await cg.get_variable(config[CONF_VOICE_ASSISTANT])))
    cg.add(var.set_port(config[CONF_PORT]))
    cg.add(var.set_token(config[CONF_TOKEN]))
