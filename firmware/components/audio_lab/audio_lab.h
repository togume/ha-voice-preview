#pragma once

#include "esphome/core/component.h"
#include "esphome/components/microphone/microphone.h"
#include "esphome/components/micro_wake_word/micro_wake_word.h"
#include "esphome/components/ring_buffer/ring_buffer.h"
#include "esphome/components/socket/socket.h"
#include "esphome/components/voice_assistant/voice_assistant.h"
#include "esphome/components/voice_kit/voice_kit.h"

#include <atomic>
#include <memory>
#include <string>

namespace esphome::audio_lab {

// Wire protocol (UDP, port 6060 by default)
//   host -> device: "<token> <command>"   commands: ping | start <port> | stop | stage <ch0> <ch1>
//                                          (stages: 0 none, 1 aec, 2 ic, 3 ns, 4 agc)
//   device -> host (to the address that sent the command):
//     "HNOK <text>"                         reply to every valid command
//   device -> host (to the address/port given in "start"):
//     "HNAU" + seq (u32 LE) + payload       raw microphone frames as the I2S driver delivers them
//                                          (16 kHz, 32-bit, 2 channels interleaved = XMOS ch0, ch1)
//     "HNEV <id> <avg> <max> <cutoff> <uptime_ms>"   microWakeWord detection (probabilities 0-255)
class AudioLab : public Component {
 public:
  void setup() override;
  void loop() override;
  float get_setup_priority() const override { return setup_priority::AFTER_WIFI; }

  void set_microphone(microphone::Microphone *mic) { this->mic_ = mic; }
  void set_voice_kit(voice_kit::VoiceKit *voice_kit) { this->voice_kit_ = voice_kit; }
  void set_micro_wake_word(micro_wake_word::MicroWakeWord *mww) { this->mww_ = mww; }
  void set_voice_assistant(voice_assistant::VoiceAssistant *va) { this->va_ = va; }
  void set_port(uint16_t port) { this->port_ = port; }
  void set_token(const std::string &token) { this->token_ = token; }

 protected:
  void handle_packet_(const char *data, size_t len, const struct sockaddr_storage &from, socklen_t from_len);
  void reply_(const struct sockaddr_storage &to, socklen_t to_len, const std::string &text);
  void start_streaming_(const struct sockaddr_storage &from, socklen_t from_len, uint16_t port);
  void stop_streaming_(const char *reason);
  static bool is_private_ipv4_(const struct sockaddr_storage &addr);
  void send_audio_();

  microphone::Microphone *mic_{nullptr};
  voice_kit::VoiceKit *voice_kit_{nullptr};
  micro_wake_word::MicroWakeWord *mww_{nullptr};
  voice_assistant::VoiceAssistant *va_{nullptr};
  uint16_t port_{6060};
  std::string token_;

  std::unique_ptr<socket::Socket> socket_;
  std::unique_ptr<ring_buffer::RingBuffer> ring_buffer_;
  std::atomic<bool> streaming_{false};
  struct sockaddr_storage dest_ {};
  socklen_t dest_len_{0};
  uint32_t last_ping_ms_{0};
  uint32_t seq_{0};
  uint32_t dropped_bytes_{0};
  std::atomic<uint32_t> bytes_since_stage_{0};
  uint32_t stage_changed_ms_{0};
  bool stage_watch_{false};
  bool stages_changed_{false};
  uint32_t session_start_ms_{0};
};

}  // namespace esphome::audio_lab
