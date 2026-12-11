#ifndef GUFO_MODELS_GEMMA4_E4B_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_GEMMA4_E4B_CHAT_TEMPLATE_HPP_

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../chat_template.hpp"

namespace gufo::models::gemma4::e4b {

/// SHA-256 of the `tokenizer.chat_template` the encoder below transcribes
/// byte-for-byte (unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF, published
/// 2026-08-20 with the reasoning-off suffix ablation).
constexpr std::string_view kArtifactTemplateSha256 =
    "35b7d0641b6fb4ee41c3bc623e85bdb7d583c40f6ae9f24514ae58a9d57119f3";

/// The token that closes every turn frame in the pinned template. The GGUF's
/// `tokenizer.ggml.eos_token_id` names `<eos>`, which chat never emits; the
/// model ends an assistant turn with this token, so stop detection accepts
/// both.
constexpr std::string_view kTurnCloseToken = "<turn|>";

/// True when a GGUF's template hashes to the pinned artifact template.
[[nodiscard]] bool TemplateMatchesArtifact(std::string_view raw_template);

struct ChatToolCall {
  std::string name;
  /// JSON object text with the call arguments, or null/empty for none.
  std::string arguments_json;
  std::string id;
  /// OpenAI transports deliver arguments as a JSON string. The template
  /// rejects that form; renderers surface its error instead of guessing.
  bool arguments_is_json_object{true};
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<ChatToolCall> tool_calls;
  /// Set on role="tool" responses; matched to a prior call's id.
  std::string tool_call_id;
  /// Optional display name on a role="tool" response.
  std::string name;
  /// Byte offsets of image parts in `content`, in order.
  std::vector<std::size_t> image_offsets;
};

/// Complete function-tool definition (`{"type":"function","function":{...}}`)
/// as the request carries it.
struct ChatTool {
  std::string definition_json;
};

struct ChatTemplateOptions {
  bool enable_thinking{false};
  bool preserve_thinking{false};
};

/// Renders the pinned Nemotron prompt: `<bos>`, `<|turn>role … <turn|>`
/// framing, the `<|channel>thought` channel, and the `<|tool>`/`<|tool_call>`
/// declaration dialect. Returns nullopt with `error` set when the template
/// would raise (for example stringified tool-call arguments).
[[nodiscard]] std::optional<std::string> RenderGemma4Chat(
    const std::vector<ChatMessage>& messages,
    const std::vector<ChatTool>& tools, const ChatTemplateOptions& options,
    bool add_generation_prompt, std::string* error,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::vector<std::size_t>* image_offsets = nullptr);

}  // namespace gufo::models::gemma4::e4b

#endif  // GUFO_MODELS_GEMMA4_E4B_CHAT_TEMPLATE_HPP_
