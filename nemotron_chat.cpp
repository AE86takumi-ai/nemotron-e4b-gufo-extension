#include "nemotron_chat.hpp"

#include <gufo/ext/json.hpp>
#include <vector>

#include "e4b/chat_template.hpp"

namespace gufo::models::gemma4::nemotron {
namespace {

std::string RoleName(ext::ChatRole role) {
  switch (role) {
    case ext::ChatRole::kSystem:
      return "system";
    case ext::ChatRole::kDeveloper:
      return "developer";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

std::string CallArgumentsJson(const ext::ChatMessage::ToolCall& call) {
  if (call.partial_arguments.has_value()) {
    return *call.partial_arguments;
  }
  std::string out = "{";
  bool first = true;
  for (const auto& argument : call.arguments) {
    if (!first) {
      out += ",";
    }
    first = false;
    out += json::Value(argument.name).dump();
    out += ":";
    if (argument.is_string) {
      out += json::Value(argument.value).dump();
    } else {
      out += argument.value;
    }
  }
  out += "}";
  return out;
}

}  // namespace

bool TemplateMatchesArtifact(const core::GgufReader& reader) {
  const auto source = reader.GetMetadataString("tokenizer.chat_template");
  return source.has_value() && e4b::TemplateMatchesArtifact(*source);
}

std::optional<std::string> RenderChat(
    std::span<const ext::ChatMessage> messages,
    std::span<const ext::ChatTool> tools, bool enable_thinking,
    bool preserve_thinking, bool add_generation_prompt, std::string* error,
    std::vector<ContentSpan>* content_spans,
    std::vector<std::size_t>* image_offsets) {
  std::vector<e4b::ChatMessage> converted;
  converted.reserve(messages.size());
  for (const auto& message : messages) {
    e4b::ChatMessage out;
    out.role = RoleName(message.role);
    out.content = message.content;
    out.reasoning_content = message.thought;
    out.tool_call_id = message.tool_call_id;
    out.name = message.name;
    std::size_t previous = 0;
    for (const auto& image : message.images) {
      if ((message.role != ext::ChatRole::kUser &&
           message.role != ext::ChatRole::kTool) ||
          image.bytes == nullptr || image.offset < previous ||
          image.offset > message.content.size()) {
        if (error != nullptr) {
          *error = "invalid image part in the Nemotron chat template";
        }
        return std::nullopt;
      }
      previous = image.offset;
      out.image_offsets.push_back(image.offset);
    }
    for (const auto& call : message.tool_calls) {
      e4b::ChatToolCall tool_call;
      tool_call.name = call.name;
      tool_call.id = call.id;
      tool_call.arguments_json = CallArgumentsJson(call);
      out.tool_calls.push_back(std::move(tool_call));
    }
    converted.push_back(std::move(out));
  }
  std::vector<e4b::ChatTool> converted_tools;
  converted_tools.reserve(tools.size());
  for (const auto& tool : tools) {
    e4b::ChatTool out;
    if (!tool.definition_json.empty()) {
      out.definition_json = tool.definition_json;
    } else {
      out.definition_json = R"({"type":"function","function":{"name":)";
      out.definition_json += json::Value(tool.name).dump();
      out.definition_json += R"(,"description":)";
      out.definition_json += json::Value(tool.description).dump();
      out.definition_json += R"(,"parameters":)";
      out.definition_json +=
          tool.parameters_json.empty() ? "{}" : tool.parameters_json;
      out.definition_json += "}}";
    }
    converted_tools.push_back(std::move(out));
  }
  e4b::ChatTemplateOptions options;
  options.enable_thinking = enable_thinking;
  options.preserve_thinking = preserve_thinking;
  return e4b::RenderGemma4Chat(converted, converted_tools, options,
                               add_generation_prompt, error, content_spans,
                               image_offsets);
}

}  // namespace gufo::models::gemma4::nemotron
