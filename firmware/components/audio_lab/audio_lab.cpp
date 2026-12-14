#include "audio_lab.h"

#include "esphome/core/hal.h"
#include "esphome/core/log.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace esphome::audio_lab {

static const char *const TAG = "audio_lab";

static constexpr size_t RING_BUFFER_BYTES = 128 * 1024;  // ~1 s of 16 kHz, 32-bit stereo
static constexpr size_t PAYLOAD_BYTES = 1400;             // multiple of 8 (one stereo 32-bit frame)
static constexpr size_t MAX_PACKETS_PER_LOOP = 48;
static constexpr uint32_t PING_TIMEOUT_MS = 20000;   // stop streaming if the host goes quiet
static constexpr uint32_t STAGE_WATCHDOG_MS = 2000;  // audio must flow again this soon after a stage change

static const char *const STAGE_NAMES[] = {"none", "aec", "ic", "ns", "agc"};

static const char *stage_name(int stage) { return (stage >= 0 && stage <= 4) ? STAGE_NAMES[stage] : "?"; }

void AudioLab::setup() {
  this->ring_buffer_ = ring_buffer::RingBuffer::create(RING_BUFFER_BYTES);
  if (this->ring_buffer_ == nullptr) {
    ESP_LOGE(TAG, "Could not allocate ring buffer");
    this->mark_failed();
    return;
  }

  this->socket_ = socket::socket_ip(SOCK_DGRAM, IPPROTO_IP);
  if (this->socket_ == nullptr) {
    ESP_LOGE(TAG, "Could not create socket");
    this->mark_failed();
    return;
  }
  this->socket_->setblocking(false);
  struct sockaddr_storage addr {};
  socklen_t sl = socket::set_sockaddr_any((struct sockaddr *) &addr, sizeof(addr), this->port_);
  if (this->socket_->bind((struct sockaddr *) &addr, sl) != 0) {
    ESP_LOGE(TAG, "Could not bind port %u", this->port_);
    this->mark_failed();
    return;
  }

  // Runs on the microphone task: copy only, never block
  this->mic_->add_data_callback([this](const microphone::AudioCapture &capture) {
    if (!this->streaming_.load(std::memory_order_relaxed)) {
      return;
    }
    this->bytes_since_stage_.fetch_add(capture.data.size(), std::memory_order_relaxed);
    const size_t written =
        this->ring_buffer_->write_without_replacement(capture.data.data(), capture.data.size(), 0, false);
    if (written < capture.data.size()) {
      this->dropped_bytes_ += capture.data.size() - written;
    }
  });

  this->mww_->add_on_wake_word_detected_callback([this](const micro_wake_word::DetectionEvent &event) {
    if (!this->streaming_.load()) {
      return;
    }
    char msg[96];
    int n = snprintf(msg, sizeof(msg), "HNEV %s %u %u %u %" PRIu32, (event.id != nullptr) ? event.id->c_str() : "?",
                     event.average_probability, event.max_probability, event.probability_cutoff, millis());
    if (n > 0) {
      this->socket_->sendto(msg, std::min<size_t>(n, sizeof(msg) - 1), 0, (struct sockaddr *) &this->dest_,
                            this->dest_len_);
    }
  });

  ESP_LOGI(TAG, "Listening on UDP port %u", this->port_);
}

void AudioLab::loop() {
  if (this->socket_ == nullptr) {
    return;
  }

  // Commands
  for (int i = 0; i < 4; i++) {
    char buf[256];
    struct sockaddr_storage from {};
    socklen_t from_len = sizeof(from);
    ssize_t n = this->socket_->recvfrom(buf, sizeof(buf) - 1, (struct sockaddr *) &from, &from_len);
    if (n <= 0) {
      break;
    }
    buf[n] = '\0';
    this->handle_packet_(buf, n, from, from_len);
  }

  if (!this->streaming_.load()) {
    return;
  }
  // Stage watchdog: audio must keep flowing after a stage change, or the factory stages go back
  if (this->stage_watch_ && (millis() - this->stage_changed_ms_ > STAGE_WATCHDOG_MS)) {
    this->stage_watch_ = false;
    if (this->bytes_since_stage_.load() == 0) {
      ESP_LOGE(TAG, "No audio after a stage change: restoring factory stages (ch0 AGC, ch1 NS)");
      this->voice_kit_->set_channel_0_stage(voice_kit::PIPELINE_STAGE_AGC);
      this->voice_kit_->set_channel_1_stage(voice_kit::PIPELINE_STAGE_NS);
      this->voice_kit_->write_pipeline_stages();
      const char msg[] = "HNEV stage_watchdog restored_factory 0 0 0";
      this->socket_->sendto(msg, sizeof(msg) - 1, 0, (struct sockaddr *) &this->dest_, this->dest_len_);
    }
  }
  if (millis() - this->last_ping_ms_ > PING_TIMEOUT_MS) {
    this->stop_streaming_("host stopped pinging");
    return;
  }
  this->send_audio_();
}

void AudioLab::send_audio_() {
  uint8_t packet[8 + PAYLOAD_BYTES];
  memcpy(packet, "HNAU", 4);
  for (size_t i = 0; i < MAX_PACKETS_PER_LOOP; i++) {
    if (this->ring_buffer_->available() < PAYLOAD_BYTES) {
      return;
    }
    size_t got = this->ring_buffer_->read(packet + 8, PAYLOAD_BYTES, 0);
    if (got == 0) {
      return;
    }
    memcpy(packet + 4, &this->seq_, 4);  // little-endian on ESP32
    this->seq_++;
    this->socket_->sendto(packet, 8 + got, 0, (struct sockaddr *) &this->dest_, this->dest_len_);
  }
}

void AudioLab::handle_packet_(const char *data, size_t len, const struct sockaddr_storage &from,
                              socklen_t from_len) {
  // "<token> <command...>"
  const size_t tlen = this->token_.size();
  if (len < tlen + 2 || data[tlen] != ' ') {
    return;
  }
  uint8_t diff = 0;
  for (size_t i = 0; i < tlen; i++) {
    diff |= static_cast<uint8_t>(data[i] ^ this->token_[i]);
  }
  if (diff != 0) {
    ESP_LOGW(TAG, "Rejected a packet with a bad token");
    return;
  }
  const char *cmd = data + tlen + 1;
  this->last_ping_ms_ = millis();

  if (strncmp(cmd, "ping", 4) == 0) {
    char text[160];
    snprintf(text, sizeof(text), "pong streaming=%d seq=%" PRIu32 " dropped=%" PRIu32 " ch0=%s ch1=%s",
             this->streaming_.load() ? 1 : 0, this->seq_, this->dropped_bytes_,
             stage_name(this->voice_kit_->read_pipeline_stage(voice_kit::MICROPHONE_CHANNEL_0)),
             stage_name(this->voice_kit_->read_pipeline_stage(voice_kit::MICROPHONE_CHANNEL_1)));
    this->reply_(from, from_len, text);
  } else if (strncmp(cmd, "start ", 6) == 0) {
    const long port = strtol(cmd + 6, nullptr, 10);
    if (port <= 0 || port > 65535) {
      this->reply_(from, from_len, "error bad port");
      return;
    }
    this->start_streaming_(from, from_len, static_cast<uint16_t>(port));
    this->reply_(from, from_len, "started");
  } else if (strncmp(cmd, "stop", 4) == 0) {
    this->stop_streaming_("host asked");
    this->reply_(from, from_len, "stopped");
  } else if (strncmp(cmd, "stage ", 6) == 0) {
    char *end = nullptr;
    const long s0 = strtol(cmd + 6, &end, 10);
    const long s1 = strtol(end, nullptr, 10);
    // Stage 0 (none) hung the whole device on 2026-12-11 (XMOS stopped sending; needed a power cycle)
    if (s0 < 1 || s0 > 4 || s1 < 1 || s1 > 4) {
      this->reply_(from, from_len, "error stage must be 1-4 (0/none is blocked: it hangs the device)");
      return;
    }
    this->bytes_since_stage_.store(0);
    this->stage_changed_ms_ = millis();
    this->stage_watch_ = true;
    this->voice_kit_->set_channel_0_stage(static_cast<voice_kit::PipelineStages>(s0));
    this->voice_kit_->set_channel_1_stage(static_cast<voice_kit::PipelineStages>(s1));
    this->voice_kit_->write_pipeline_stages();
    char text[64];
    snprintf(text, sizeof(text), "stage ch0=%s ch1=%s",
             stage_name(this->voice_kit_->read_pipeline_stage(voice_kit::MICROPHONE_CHANNEL_0)),
             stage_name(this->voice_kit_->read_pipeline_stage(voice_kit::MICROPHONE_CHANNEL_1)));
    ESP_LOGI(TAG, "XMOS %s", text);
    this->reply_(from, from_len, text);
  } else {
    this->reply_(from, from_len, "error unknown command");
  }
}

void AudioLab::reply_(const struct sockaddr_storage &to, socklen_t to_len, const std::string &text) {
  std::string msg = "HNOK " + text;
  this->socket_->sendto(msg.data(), msg.size(), 0, (struct sockaddr *) &to, to_len);
}

void AudioLab::start_streaming_(const struct sockaddr_storage &from, socklen_t from_len, uint16_t port) {
  this->dest_ = from;
  this->dest_len_ = from_len;
  if (from.ss_family == AF_INET) {
    reinterpret_cast<struct sockaddr_in *>(&this->dest_)->sin_port = htons(port);
  }
#if LWIP_IPV6
  else if (from.ss_family == AF_INET6) {
    reinterpret_cast<struct sockaddr_in6 *>(&this->dest_)->sin6_port = htons(port);
  }
#endif
  // Drop anything left from a previous session (streaming_ is false, so nothing is being written)
  uint8_t scratch[256];
  while (this->ring_buffer_->read(scratch, sizeof(scratch), 0) > 0) {
  }
  this->seq_ = 0;
  this->dropped_bytes_ = 0;
  // Test clips must never reach Home Assistant as real commands
  this->va_->set_inhibit(true);
  this->streaming_.store(true);
  ESP_LOGI(TAG, "Streaming raw microphone audio to port %u; voice assistant inhibited", port);
}

void AudioLab::stop_streaming_(const char *reason) {
  if (!this->streaming_.exchange(false)) {
    return;
  }
  this->va_->set_inhibit(false);
  ESP_LOGI(TAG, "Stopped streaming (%s); voice assistant enabled", reason);
}

}  // namespace esphome::audio_lab
