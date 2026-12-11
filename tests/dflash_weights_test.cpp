#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "dflash/weights.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace dflash = gufo::models::gemma4::dflash;
using gemma4_test::GgufImage;
using gemma4_test::I32Array;
using gemma4_test::Metadata;
using gemma4_test::Require;
using gemma4_test::Tensors;
using gemma4_test::TensorSpec;
using gufo::core::GgmlType;

namespace {

constexpr std::uint32_t kHidden = 64;
constexpr std::uint32_t kFfn = 128;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 16;
constexpr std::uint32_t kBlock = 8;
constexpr std::uint32_t kWindow = 16;

std::vector<std::uint8_t> Q8(std::uint64_t cols, std::uint64_t rows) {
  return std::vector<std::uint8_t>(
      static_cast<std::size_t>(cols / 32 * 34 * rows), 0);
}

std::vector<std::uint8_t> F32(std::uint64_t count) {
  return std::vector<std::uint8_t>(count * sizeof(float), 0);
}

Metadata DflashMetadata() {
  return {
      {"general.architecture", std::string("dflash")},
      {"dflash.embedding_length", kHidden},
      {"dflash.feed_forward_length", kFfn},
      {"dflash.block_count", kLayers},
      {"dflash.attention.head_count", kHeads},
      {"dflash.attention.head_count_kv", kKvHeads},
      {"dflash.attention.key_length", kHeadDim},
      {"dflash.attention.value_length", kHeadDim},
      {"dflash.attention.layer_norm_rms_epsilon", 1e-6F},
      {"dflash.rope.freq_base", 1000000.0F},
      {"dflash.block_size", kBlock},
      {"dflash.attention.sliding_window", kWindow},
      {"dflash.embedding_scale", std::sqrt(static_cast<float>(kHidden))},
      {"dflash.attention.causal", false},
      {"dflash.target_layers", I32Array{{1, 3}}},
      {"tokenizer.ggml.mask_token_id", std::uint32_t{4}},
  };
}

Tensors DflashTensors() {
  Tensors tensors;
  const std::uint64_t taps = 2;
  const std::uint64_t attention = kHeads * kHeadDim;
  const std::uint64_t kv = kKvHeads * kHeadDim;
  tensors["fc.weight"] = {
      {taps * kHidden, kHidden}, GgmlType::kQ8_0, Q8(taps * kHidden, kHidden)};
  tensors["enc.output_norm.weight"] = {{kHidden}, GgmlType::kF32, F32(kHidden)};
  tensors["output_norm.weight"] = {{kHidden}, GgmlType::kF32, F32(kHidden)};
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    tensors[p + "attn_norm.weight"] = {{kHidden}, GgmlType::kF32, F32(kHidden)};
    tensors[p + "attn_q.weight"] = {
        {kHidden, attention}, GgmlType::kQ8_0, Q8(kHidden, attention)};
    tensors[p + "attn_k.weight"] = {
        {kHidden, kv}, GgmlType::kQ8_0, Q8(kHidden, kv)};
    tensors[p + "attn_v.weight"] = {
        {kHidden, kv}, GgmlType::kQ8_0, Q8(kHidden, kv)};
    tensors[p + "attn_q_norm.weight"] = {
        {kHeadDim}, GgmlType::kF32, F32(kHeadDim)};
    tensors[p + "attn_k_norm.weight"] = {
        {kHeadDim}, GgmlType::kF32, F32(kHeadDim)};
    tensors[p + "attn_output.weight"] = {
        {attention, kHidden}, GgmlType::kQ8_0, Q8(attention, kHidden)};
    tensors[p + "ffn_norm.weight"] = {{kHidden}, GgmlType::kF32, F32(kHidden)};
    tensors[p + "ffn_gate.weight"] = {
        {kHidden, kFfn}, GgmlType::kQ8_0, Q8(kHidden, kFfn)};
    tensors[p + "ffn_up.weight"] = {
        {kHidden, kFfn}, GgmlType::kQ8_0, Q8(kHidden, kFfn)};
    tensors[p + "ffn_down.weight"] = {
        {kFfn, kHidden}, GgmlType::kQ8_0, Q8(kFfn, kHidden)};
  }
  return tensors;
}

void Check(const GgufImage& image) {
  Require(image.reader() != nullptr, image.error());
  std::string error;
  const auto weights =
      dflash::DflashWeights::Bind(*image.reader(), kHidden, 8, &error);
  Require(weights.has_value(), "DFlash weights did not bind: " + error);
  const auto& c = weights->config;
  Require(c.hidden_size == kHidden, "hidden width");
  Require(c.num_layers == kLayers, "layer count");
  Require(c.block_size == kBlock, "block size");
  Require(c.sliding_window == kWindow, "sliding window");
  Require(c.mask_token_id == 4, "mask token");
  Require(c.target_layer_count == 2, "target tap count");
  Require(c.target_layers[0] == 0 && c.target_layers[1] == 2,
          "target taps normalize to zero-based outputs");
  Require(weights->fc.cols == 2 * kHidden && weights->fc.rows == kHidden,
          "fc shape");
  Require(weights->layers.size() == kLayers, "layer weights");
  Require(weights->layers[1].attn_q.rows == kHeads * kHeadDim,
          "attention width");
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    const GgufImage good(DflashMetadata(), DflashTensors());
    Check(good);

    if (const char* dflash_path = std::getenv("GUFO_GEMMA4_DFLASH")) {
      const char* target_path = std::getenv("GUFO_GEMMA4_GGUF");
      Require(target_path != nullptr,
              "GUFO_GEMMA4_DFLASH needs GUFO_GEMMA4_GGUF");
      std::string error;
      auto target = gufo::core::GgufReader::OpenFile(target_path, &error);
      Require(target != nullptr, error);
      const auto target_weights =
          gufo::models::gemma4::ModelWeights::Bind(*target, &error);
      Require(target_weights.has_value(), error);
      auto drafter = gufo::core::GgufReader::OpenFile(dflash_path, &error);
      Require(drafter != nullptr, error);
      const auto weights = dflash::DflashWeights::Bind(
          *drafter, target_weights->config.hidden_size,
          target_weights->config.num_layers, &error);
      Require(weights.has_value(), error);
      Require(weights->config.hidden_size == 2560, "E4B hidden width");
      Require(weights->config.num_layers == 5, "E4B drafter layers");
      Require(weights->config.num_heads == 32, "E4B draft heads");
      Require(weights->config.num_kv_heads == 8, "E4B draft KV heads");
      Require(weights->config.head_dim == 128, "E4B draft head width");
      Require(weights->config.block_size == 8, "E4B block size");
      Require(weights->config.sliding_window == 1024, "E4B draft window");
      Require(weights->config.target_layer_count == 5, "E4B target taps");
      Require(weights->config.target_layers[0] == 5 &&
                  weights->config.target_layers[1] == 11 &&
                  weights->config.target_layers[2] == 17 &&
                  weights->config.target_layers[3] == 23 &&
                  weights->config.target_layers[4] == 35,
              "E4B target taps normalize to layers 5, 11, 17, 23, 35");
      Require(weights->fc.cols == 5 * 2560 && weights->fc.rows == 2560,
              "E4B fc shape");
    }

    auto causal = DflashMetadata();
    causal["dflash.attention.causal"] = true;
    const GgufImage bad_causal(causal, DflashTensors());
    Require(!dflash::DflashWeights::Bind(*bad_causal.reader(), kHidden, 8)
                 .has_value(),
            "causal drafter must be rejected");

    auto tap = DflashMetadata();
    tap["dflash.target_layers"] = I32Array{{1, 9}};
    const GgufImage bad_tap(tap, DflashTensors());
    Require(
        !dflash::DflashWeights::Bind(*bad_tap.reader(), kHidden, 8).has_value(),
        "tap past the target must be rejected");

    auto missing = DflashTensors();
    missing.erase("blk.0.ffn_down.weight");
    const GgufImage bad_missing(DflashMetadata(), missing);
    Require(!dflash::DflashWeights::Bind(*bad_missing.reader(), kHidden, 8)
                 .has_value(),
            "missing projection must be rejected");

    auto extra = DflashTensors();
    extra["selector_hidden.weight"] = {
        {4, kHidden}, GgmlType::kF32, F32(4 * kHidden)};
    const GgufImage bad_extra(DflashMetadata(), extra);
    Require(!dflash::DflashWeights::Bind(*bad_extra.reader(), kHidden, 8)
                 .has_value(),
            "DFlash2 selector must be rejected");
  });
}
