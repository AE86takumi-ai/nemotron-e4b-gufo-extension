#include "dflash/weights.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <variant>

namespace gufo::models::gemma4::dflash {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ4_0:
      return {32, 18};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

constexpr std::initializer_list<GgmlType> kProjection = {
    GgmlType::kQ8_0, GgmlType::kQ4_0, GgmlType::kQ5_0,
    GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K};
constexpr std::initializer_list<GgmlType> kVector = {GgmlType::kF32};

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::initializer_list<GgmlType> types = kProjection,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    if (got_cols != cols || got_rows != rows || d.size() > 2) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + "], expected [" + std::to_string(cols) +
           ", " + std::to_string(rows) + "]");
      return t;
    }
    bool type_ok = false;
    for (const auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.name = info->name;
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        if (t.SizeBytes() > regions[i].size - t.file_offset) {
          Fail("tensor " + name + " runs past its shard");
          return {};
        }
        break;
      }
    }
    return t;
  }
};

[[nodiscard]] std::optional<std::vector<std::uint64_t>> IntegerArray(
    const core::GgufReader& reader, std::string_view key) {
  const auto* value = reader.FindMetadata(key);
  if (value == nullptr) {
    return std::nullopt;
  }
  if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&value->value)) {
    return *u;
  }
  if (const auto* i = std::get_if<std::vector<std::int64_t>>(&value->value)) {
    std::vector<std::uint64_t> out;
    out.reserve(i->size());
    for (const std::int64_t item : *i) {
      if (item < 0) {
        return std::nullopt;
      }
      out.push_back(static_cast<std::uint64_t>(item));
    }
    return out;
  }
  return std::nullopt;
}

}  // namespace

std::optional<DflashWeights> DflashWeights::Bind(const core::GgufReader& reader,
                                                 std::uint32_t target_hidden,
                                                 std::uint32_t target_layers,
                                                 std::string* error_msg) {
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (!architecture.has_value() ||
      *architecture != DflashConfig::kArchitecture) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash drafter requires general.architecture='dflash'";
    }
    return std::nullopt;
  }

  DflashWeights weights;
  auto& c = weights.config;
  const auto hidden = reader.GetMetadataUint32("dflash.embedding_length");
  const auto intermediate =
      reader.GetMetadataUint32("dflash.feed_forward_length");
  const auto layers = reader.GetMetadataUint32("dflash.block_count");
  const auto heads = reader.GetMetadataUint32("dflash.attention.head_count");
  const auto kv_heads =
      reader.GetMetadataUint32("dflash.attention.head_count_kv");
  const auto head_dim = reader.GetMetadataUint32("dflash.attention.key_length");
  const auto value_dim =
      reader.GetMetadataUint32("dflash.attention.value_length");
  const auto block_size = reader.GetMetadataUint32("dflash.block_size");
  const auto window =
      reader.GetMetadataUint32("dflash.attention.sliding_window");
  const auto mask = reader.GetMetadataUint32("tokenizer.ggml.mask_token_id");
  const auto eps =
      reader.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon");
  const auto theta = reader.GetMetadataFloat32("dflash.rope.freq_base");
  const auto scale = reader.GetMetadataFloat32("dflash.embedding_scale");
  const auto causal = reader.GetMetadataBool("dflash.attention.causal");
  if (!hidden || !intermediate || !layers || !heads || !kv_heads || !head_dim ||
      !value_dim || !block_size || !window || !mask || !eps || !theta ||
      !scale || !causal) {
    if (error_msg != nullptr) {
      std::string missing;
      const auto note = [&missing](bool present, const char* name) {
        if (!present) {
          if (!missing.empty()) {
            missing += ", ";
          }
          missing += name;
        }
      };
      note(hidden.has_value(), "dflash.embedding_length");
      note(intermediate.has_value(), "dflash.feed_forward_length");
      note(layers.has_value(), "dflash.block_count");
      note(heads.has_value(), "dflash.attention.head_count");
      note(kv_heads.has_value(), "dflash.attention.head_count_kv");
      note(head_dim.has_value(), "dflash.attention.key_length");
      note(value_dim.has_value(), "dflash.attention.value_length");
      note(block_size.has_value(), "dflash.block_size");
      note(window.has_value(), "dflash.attention.sliding_window");
      note(mask.has_value(), "tokenizer.ggml.mask_token_id");
      note(eps.has_value(), "dflash.attention.layer_norm_rms_epsilon");
      note(theta.has_value(), "dflash.rope.freq_base");
      note(scale.has_value(), "dflash.embedding_scale");
      note(causal.has_value(), "dflash.attention.causal");
      *error_msg = "DFlash drafter is missing required metadata: " + missing;
    }
    return std::nullopt;
  }

  c.hidden_size = *hidden;
  c.intermediate_size = *intermediate;
  c.num_layers = *layers;
  c.num_heads = *heads;
  c.num_kv_heads = *kv_heads;
  c.head_dim = *head_dim;
  c.block_size = *block_size;
  c.sliding_window = *window;
  c.mask_token_id = *mask;
  c.rms_eps = *eps;
  c.rope_theta = *theta;
  c.embedding_scale = *scale;

  if (c.hidden_size != target_hidden) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash hidden width " + std::to_string(c.hidden_size) +
                   " does not match the target's " +
                   std::to_string(target_hidden);
    }
    return std::nullopt;
  }
  if (c.num_layers == 0 || c.num_heads == 0 || c.num_kv_heads == 0 ||
      c.head_dim == 0 || c.num_heads % c.num_kv_heads != 0 ||
      *value_dim != c.head_dim || c.block_size < 2 ||
      c.sliding_window < c.block_size || c.embedding_scale <= 0.0F ||
      c.rms_eps <= 0.0F || c.rope_theta <= 0.0F || *causal) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash drafter has an unsupported topology";
    }
    return std::nullopt;
  }

  const auto taps = IntegerArray(reader, "dflash.target_layers");
  if (!taps.has_value() || taps->empty() ||
      taps->size() > DflashConfig::kMaxTargetLayers) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash drafter needs 1..8 'dflash.target_layers' entries";
    }
    return std::nullopt;
  }
  for (const std::uint64_t encoded : *taps) {
    if (encoded == 0 || encoded > std::numeric_limits<std::uint32_t>::max() ||
        encoded > target_layers) {
      if (error_msg != nullptr) {
        *error_msg = "DFlash target layer index " + std::to_string(encoded) +
                     " is outside the target's " +
                     std::to_string(target_layers) + " layers";
      }
      return std::nullopt;
    }
    const auto normalized = static_cast<std::uint32_t>(encoded - 1U);
    if (c.target_layer_count != 0 &&
        normalized <= c.target_layers[c.target_layer_count - 1]) {
      if (error_msg != nullptr) {
        *error_msg = "DFlash target layers must strictly increase";
      }
      return std::nullopt;
    }
    c.target_layers[c.target_layer_count++] = normalized;
  }

  Binder bind{reader, error_msg};
  const std::uint64_t hidden64 = c.hidden_size;
  const std::uint64_t feature_width =
      static_cast<std::uint64_t>(c.target_layer_count) * hidden64;
  weights.fc = bind.Get("fc.weight", feature_width, hidden64);
  weights.enc_norm = bind.Get("enc.output_norm.weight", hidden64, 1, kVector);
  weights.output_norm = bind.Get("output_norm.weight", hidden64, 1, kVector);

  const std::uint64_t attention =
      static_cast<std::uint64_t>(c.num_heads) * c.head_dim;
  const std::uint64_t kv =
      static_cast<std::uint64_t>(c.num_kv_heads) * c.head_dim;
  weights.layers.resize(c.num_layers);
  for (std::uint32_t i = 0; i < c.num_layers && bind.ok; ++i) {
    const std::string prefix = "blk." + std::to_string(i) + ".";
    auto& l = weights.layers[i];
    l.attn_norm = bind.Get(prefix + "attn_norm.weight", hidden64, 1, kVector);
    l.attn_q = bind.Get(prefix + "attn_q.weight", hidden64, attention);
    l.attn_k = bind.Get(prefix + "attn_k.weight", hidden64, kv);
    l.attn_v = bind.Get(prefix + "attn_v.weight", hidden64, kv);
    l.attn_q_norm =
        bind.Get(prefix + "attn_q_norm.weight", c.head_dim, 1, kVector);
    l.attn_k_norm =
        bind.Get(prefix + "attn_k_norm.weight", c.head_dim, 1, kVector);
    l.attn_output =
        bind.Get(prefix + "attn_output.weight", attention, hidden64);
    l.ffn_norm = bind.Get(prefix + "ffn_norm.weight", hidden64, 1, kVector);
    l.ffn_gate =
        bind.Get(prefix + "ffn_gate.weight", hidden64, c.intermediate_size);
    l.ffn_up =
        bind.Get(prefix + "ffn_up.weight", hidden64, c.intermediate_size);
    l.ffn_down =
        bind.Get(prefix + "ffn_down.weight", c.intermediate_size, hidden64);
    // The E4B drafter has no post-norms, layer scale, private embedding or
    // selector; reject a file that would need them instead of silently
    // dropping the tensors.
    for (const std::string_view extra :
         {"attn_post_norm.weight", "ffn_post_norm.weight",
          "layer_output_scale.weight", "attn_sinks.weight"}) {
      if (reader.HasTensor(prefix + std::string(extra))) {
        bind.Fail("unsupported DFlash tensor " + prefix + std::string(extra));
      }
    }
  }
  if (bind.ok) {
    for (const std::string_view extra :
         {"token_embd.weight", "output.weight", "selector_predecessor.weight",
          "selector_successor.weight", "selector_hidden.weight", "d2t"}) {
      if (reader.HasTensor(extra)) {
        bind.Fail("unsupported DFlash tensor " + std::string(extra));
      }
    }
  }
  if (!bind.ok) {
    return std::nullopt;
  }
  return weights;
}

}  // namespace gufo::models::gemma4::dflash
