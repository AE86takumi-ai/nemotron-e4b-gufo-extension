#ifndef GUFO_MODELS_GEMMA4_DFLASH_WEIGHTS_HPP_
#define GUFO_MODELS_GEMMA4_DFLASH_WEIGHTS_HPP_

#include <array>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../weights.hpp"

namespace gufo::models::gemma4::dflash {

/// Architecture parameters of an NVIDIA DFlash drafter (`general.architecture
/// = "dflash"`). The E4B artifact is a five-layer, non-causal block-diffusion
/// transformer that reads five target-layer residuals through `fc`.
struct DflashConfig {
  static constexpr std::string_view kArchitecture = "dflash";
  /// Most target taps one drafter may declare (the E4B artifact has five).
  static constexpr std::uint32_t kMaxTargetLayers = 8;

  std::uint32_t hidden_size{0};        ///< embedding_length, 2560
  std::uint32_t intermediate_size{0};  ///< feed_forward_length, 5120
  std::uint32_t num_layers{0};         ///< block_count, 5
  std::uint32_t num_heads{0};          ///< attention.head_count, 32
  std::uint32_t num_kv_heads{0};       ///< attention.head_count_kv, 8
  std::uint32_t head_dim{0};           ///< attention.key_length, 128
  std::uint32_t block_size{0};         ///< dflash.block_size, 8
  std::uint32_t sliding_window{0};     ///< attention.sliding_window, 1024
  std::uint32_t mask_token_id{0};      ///< tokenizer.ggml.mask_token_id, 4
  std::uint32_t target_layer_count{0};
  /// Zero-based target layer *outputs* in fc order. GGUF stores layer-input
  /// indices (N means the output of layer N - 1).
  std::array<std::uint32_t, kMaxTargetLayers> target_layers{};
  float rms_eps{1e-6F};         ///< attention.layer_norm_rms_epsilon
  float rope_theta{1e6F};       ///< rope.freq_base
  float embedding_scale{0.0F};  ///< embedding_scale, sqrt(hidden_size)

  [[nodiscard]] std::uint32_t AttentionSize() const noexcept {
    return num_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t KvSize() const noexcept {
    return num_kv_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t FeatureWidth() const noexcept {
    return target_layer_count * hidden_size;
  }
  /// The draft block's first token is the anchor; the remaining block_size - 1
  /// rows are mask positions and become draft tokens.
  [[nodiscard]] std::uint32_t MaxDraftTokens() const noexcept {
    return block_size == 0 ? 0 : block_size - 1;
  }
};

/// One DFlash decoder layer. Every tensor is stored in the drafter GGUF; the
/// target's token embedding and tied output head are used instead of a
/// private embedding or lm_head.
struct DflashLayerWeights {
  TensorRef attn_norm;    ///< [hidden]
  TensorRef attn_q;       ///< [hidden -> heads * head_dim]
  TensorRef attn_k;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_v;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_q_norm;  ///< [head_dim]
  TensorRef attn_k_norm;  ///< [head_dim]
  TensorRef attn_output;  ///< [heads * head_dim -> hidden]
  TensorRef ffn_norm;     ///< [hidden]
  TensorRef ffn_gate;     ///< [hidden -> intermediate]
  TensorRef ffn_up;       ///< [hidden -> intermediate]
  TensorRef ffn_down;     ///< [intermediate -> hidden]
};

/// Everything the DFlash forward needs from the drafter artifact. Payloads
/// stay mapped and untouched; only headers are read.
struct DflashWeights {
  DflashConfig config;
  TensorRef fc;           ///< [target_layer_count * hidden -> hidden]
  TensorRef enc_norm;     ///< [hidden] after fc
  TensorRef output_norm;  ///< [hidden] before the target head
  std::vector<DflashLayerWeights> layers;

  /// Binds and validates the drafter against the target's hidden width.
  /// `target_layers` is the target model's layer count, used to reject taps
  /// past its end.
  [[nodiscard]] static std::optional<DflashWeights> Bind(
      const core::GgufReader& reader, std::uint32_t target_hidden,
      std::uint32_t target_layers, std::string* error_msg = nullptr);
};

}  // namespace gufo::models::gemma4::dflash

#endif  // GUFO_MODELS_GEMMA4_DFLASH_WEIGHTS_HPP_
