#ifndef GUFO_MODELS_GEMMA4_NEMOTRON_CHAT_HPP_
#define GUFO_MODELS_GEMMA4_NEMOTRON_CHAT_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <span>
#include <string>

#include "chat_template.hpp"

namespace gufo::models::gemma4::nemotron {

/// True when the GGUF carries the pinned Nemotron 3.5 Bolt E4B template.
[[nodiscard]] bool TemplateMatchesArtifact(const core::GgufReader& reader);

/// Renders the pinned Nemotron prompt for a host chat request.
[[nodiscard]] std::optional<std::string> RenderChat(
    std::span<const ext::ChatMessage> messages,
    std::span<const ext::ChatTool> tools, bool enable_thinking,
    bool preserve_thinking, bool add_generation_prompt, std::string* error,
    std::vector<ContentSpan>* content_spans,
    std::vector<std::size_t>* image_offsets);

}  // namespace gufo::models::gemma4::nemotron

#endif  // GUFO_MODELS_GEMMA4_NEMOTRON_CHAT_HPP_
