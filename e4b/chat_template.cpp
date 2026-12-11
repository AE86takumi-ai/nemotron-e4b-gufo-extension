#include "e4b/chat_template.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <format>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <span>
#include <vector>

// Hand-transcription of the pinned Nemotron Gemma 4 chat template. Every
// branch follows the GGUF template pinned by kArtifactTemplateSha256
// (fixture e4b/tests/fixtures/chat_template_goldens.json); the
// conversational_mode pre-pass is intentionally absent because the runtime
// never sets that flag. Truthiness, |trim, |upper and |dictsort follow the
// transformers jinja environment: Python truthiness, str.strip() over Unicode
// whitespace, UTF-8 byte order for sorting.

namespace gufo::models::gemma4::e4b {

namespace {

constexpr std::string_view kQuote = "<|\"|>";
constexpr std::string_view kTurnOpen = "<|turn>";
constexpr std::string_view kTurnClose = "<turn|>\n";
constexpr std::string_view kThoughtOpen = "<|channel>thought\n";

struct PromptText {
  std::string text;
  std::vector<ContentSpan>* spans;

  void operator+=(std::string_view framing) { text += framing; }

  void AppendContent(std::string_view content) {
    if (spans && !content.empty()) {
      spans->push_back({text.size(), content.size()});
    }
    text += content;
  }
};

// ---- Template value helpers over gufo::json ------------------------------

bool Truthy(const json::Value* value) {
  if (value == nullptr) {
    return false;  // Undefined / None
  }
  if (value->is_object() || value->is_array()) {
    return !value->empty();
  }
  if (value->is_null()) {
    return false;
  }
  if (value->is_bool()) {
    return value->as_bool();
  }
  if (value->is_number()) {
    return value->as_double() != 0.0;
  }
  if (value->is_string()) {
    return !value->str().empty();
  }
  return true;
}

std::string Upper(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return std::toupper(c); });
  return out;
}

bool IsPyWhitespaceCpt(std::uint32_t cpt) {
  // Python str.strip(): ASCII controls plus the Unicode white-space set.
  switch (cpt) {
    case 0x09:
    case 0x0A:
    case 0x0B:
    case 0x0C:
    case 0x0D:
    case 0x1C:
    case 0x1D:
    case 0x1E:
    case 0x1F:
    case 0x20:
    case 0x85:
    case 0xA0:
    case 0x1680:
    case 0x2000:
    case 0x2001:
    case 0x2002:
    case 0x2003:
    case 0x2004:
    case 0x2005:
    case 0x2006:
    case 0x2007:
    case 0x2008:
    case 0x2009:
    case 0x200A:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      return false;
  }
}

std::size_t Utf8Len(unsigned char b0) {
  if (b0 < 0x80)
    return 1;
  if ((b0 & 0xE0) == 0xC0)
    return 2;
  if ((b0 & 0xF0) == 0xE0)
    return 3;
  if ((b0 & 0xF8) == 0xF0)
    return 4;
  return 1;
}

std::uint32_t Utf8Cpt(std::string_view s, std::size_t i) {
  const auto b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80)
    return b0;
  if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size())
    return ((b0 & 0x1FU) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3FU);
  if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size())
    return ((b0 & 0x0FU) << 12) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3FU) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3FU);
  if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size())
    return ((b0 & 0x07U) << 18) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3FU) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3FU) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3FU);
  return b0;
}

/// Python str.strip().
std::string_view TrimView(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end) {
    const std::size_t len = Utf8Len(static_cast<unsigned char>(text[begin]));
    if (!IsPyWhitespaceCpt(Utf8Cpt(text, begin)))
      break;
    begin += len;
  }
  while (begin < end) {
    // Walk back from the end: find the start of the last code point.
    std::size_t last = end - 1;
    while (last > begin &&
           (static_cast<unsigned char>(text[last]) & 0xC0) == 0x80) {
      --last;
    }
    if (!IsPyWhitespaceCpt(Utf8Cpt(text, last)))
      break;
    end = last;
  }
  return text.substr(begin, end - begin);
}

std::string Trim(std::string_view text) {
  return std::string(TrimView(text));
}

/// Python str() of a JSON scalar in template position (soft str: missing
/// values render as empty text through |upper).
std::string ScalarText(const json::Value* value) {
  if (value == nullptr) {
    return {};
  }
  if (value->is_string()) {
    return value->str();
  }
  return {};
}

std::string NumberText(const json::Value& value) {
  const double number = value.as_double();
  double integral = 0.0;
  if (std::modf(number, &integral) == 0.0 &&
      std::abs(number) < 9.007199254740992e15) {
    return std::format("{}", static_cast<long long>(integral));
  }
  return std::format("{}", number);  // shortest round-trip
}

std::vector<std::pair<std::string_view, const json::Value*>> SortedMembers(
    const json::Value& object) {
  std::vector<std::pair<std::string_view, const json::Value*>> members;
  for (const auto& [key, value] : object.members()) {
    members.emplace_back(key, &value);
  }
  std::sort(members.begin(), members.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return members;
}

// ---- format_argument ------------------------------------------------------

void FormatArgument(const json::Value& value, bool escape_keys,
                    PromptText& out) {
  if (value.is_null()) {
    out += "null";
  } else if (value.is_string()) {
    out += kQuote;
    out.AppendContent(value.str());
    out += kQuote;
  } else if (value.is_bool()) {
    out += value.as_bool() ? "true" : "false";
  } else if (value.is_number()) {
    out += NumberText(value);
  } else if (value.is_object()) {
    out += "{";
    bool first = true;
    for (const auto& [key, member] : SortedMembers(value)) {
      if (!first)
        out += ",";
      first = false;
      if (escape_keys) {
        out += kQuote;
        out.AppendContent(key);
        out += kQuote;
      } else {
        out.AppendContent(key);
      }
      out += ":";
      FormatArgument(*member, escape_keys, out);
    }
    out += "}";
  } else if (value.is_array()) {
    out += "[";
    const auto& items = value.items();
    for (std::size_t i = 0; i < items.size(); ++i) {
      FormatArgument(items[i], escape_keys, out);
      if (i + 1 < items.size())
        out += ",";
    }
    out += "]";
  }
}

// ---- format_parameters ----------------------------------------------------

constexpr std::string_view kStandardKeys[] = {
    "description", "type", "properties", "required", "nullable"};

void FormatParameters(const json::Value& properties, bool filter_keys,
                      PromptText& out) {
  bool first = false;
  for (const auto& [key, value] : SortedMembers(properties)) {
    if (filter_keys && std::find(kStandardKeys, std::end(kStandardKeys), key) !=
                           std::end(kStandardKeys)) {
      continue;
    }
    if (first)
      out += ",";
    first = true;
    out.AppendContent(key);
    out += ":{";
    bool add_comma = false;
    const std::string type = Upper(ScalarText(value->find("type")));
    if (const auto* description = value->find("description");
        Truthy(description)) {
      out += "description:";
      out += kQuote;
      out.AppendContent(description->str());
      out += kQuote;
      add_comma = true;
    }
    if (type == "STRING") {
      if (const auto* enum_values = value->find("enum"); Truthy(enum_values)) {
        if (add_comma)
          out += ",";
        add_comma = true;
        out += "enum:";
        FormatArgument(*enum_values, true, out);
      }
    } else if (type == "ARRAY") {
      const auto* items = value->find("items");
      if (items != nullptr && items->is_object() && !items->empty()) {
        if (add_comma)
          out += ",";
        add_comma = true;
        out += "items:{";
        bool inner_first = false;
        for (const auto& [item_key, item_value] : SortedMembers(*items)) {
          if (item_value->is_null())
            continue;
          if (inner_first)
            out += ",";
          inner_first = true;
          if (item_key == "properties") {
            out += "properties:{";
            if (item_value->is_object()) {
              FormatParameters(*item_value, false, out);
            }
            out += "}";
          } else if (item_key == "required") {
            out += "required:[";
            const auto& required = item_value->items();
            for (std::size_t i = 0; i < required.size(); ++i) {
              out += kQuote;
              out.AppendContent(required[i].str());
              out += kQuote;
              if (i + 1 < required.size())
                out += ",";
            }
            out += "]";
          } else if (item_key == "type") {
            out += "type:";
            if (item_value->is_string()) {
              out += kQuote;
              out.AppendContent(Upper(item_value->str()));
              out += kQuote;
            } else if (item_value->is_array()) {
              // map('upper') | list: soft-string each element, uppercase.
              out += "[";
              const auto& types = item_value->items();
              for (std::size_t i = 0; i < types.size(); ++i) {
                out += kQuote;
                out.AppendContent(Upper(ScalarText(&types[i])));
                out += kQuote;
                if (i + 1 < types.size())
                  out += ",";
              }
              out += "]";
            } else {
              out += kQuote;
              out.AppendContent(Upper(ScalarText(item_value)));
              out += kQuote;
            }
          } else {
            out.AppendContent(item_key);
            out += ":";
            FormatArgument(*item_value, true, out);
          }
        }
        out += "}";
      }
    }
    if (Truthy(value->find("nullable"))) {
      if (add_comma)
        out += ",";
      add_comma = true;
      out += "nullable:true";
    }
    if (type == "OBJECT") {
      const auto* nested = value->find("properties");
      if (nested != nullptr && nested->is_object()) {
        if (add_comma)
          out += ",";
        add_comma = true;
        out += "properties:{";
        FormatParameters(*nested, false, out);
        out += "}";
      } else if (value->is_object()) {
        if (add_comma)
          out += ",";
        add_comma = true;
        out += "properties:{";
        FormatParameters(*value, true, out);
        out += "}";
      }
      if (const auto* required = value->find("required"); Truthy(required)) {
        if (add_comma)
          out += ",";
        add_comma = true;
        out += "required:[";
        const auto& names = required->items();
        for (std::size_t i = 0; i < names.size(); ++i) {
          out += kQuote;
          out.AppendContent(names[i].str());
          out += kQuote;
          if (i + 1 < names.size())
            out += ",";
        }
        out += "]";
      }
    }
    if (add_comma)
      out += ",";
    out += "type:";
    out += kQuote;
    out.AppendContent(type);
    out += kQuote;
    out += "}";
  }
}

// ---- format_function_declaration ------------------------------------------

void AppendFunctionDeclaration(const json::Value& function, PromptText& out) {
  out += "declaration:";
  out.AppendContent(ScalarText(function.find("name")));
  out += "{description:";
  out += kQuote;
  out.AppendContent(ScalarText(function.find("description")));
  out += kQuote;
  const json::Value* params = function.find("parameters");
  if (Truthy(params)) {
    out += ",parameters:{";
    if (const json::Value* properties = params->find("properties");
        Truthy(properties)) {
      out += "properties:{";
      FormatParameters(*properties, false, out);
      out += "},";
    }
    if (const json::Value* required = params->find("required");
        Truthy(required)) {
      out += "required:[";
      const auto& names = required->items();
      for (std::size_t i = 0; i < names.size(); ++i) {
        out += kQuote;
        out.AppendContent(names[i].str());
        out += kQuote;
        if (i + 1 < names.size())
          out += ",";
      }
      out += "],";
    }
    if (const json::Value* type = params->find("type"); Truthy(type)) {
      out += "type:";
      out += kQuote;
      out.AppendContent(Upper(ScalarText(type)));
      out += kQuote;
      out += "}";
    }
  }
  if (const json::Value* response = function.find("response");
      response != nullptr) {
    out += ",response:{";
    if (Truthy(response->find("description"))) {
      out += "description:";
      out += kQuote;
      out.AppendContent(ScalarText(response->find("description")));
      out += kQuote;
      out += ",";
    }
    if (Upper(ScalarText(response->find("type"))) == "OBJECT") {
      out += "type:";
      out += kQuote;
      out += Upper(ScalarText(response->find("type")));
      out += kQuote;
      out += "}";
    }
  }
  out += "}";
}

// ---- strip_thinking -------------------------------------------------------

std::string StripThinking(std::string_view text) {
  std::string result;
  std::size_t pos = 0;
  while (true) {
    const auto cut = text.find("<channel|>", pos);
    std::string_view part = cut == std::string_view::npos
                                ? text.substr(pos)
                                : text.substr(pos, cut - pos);
    const auto open = part.find("<|channel>");
    if (open != std::string_view::npos) {
      part = part.substr(0, open);
    }
    result.append(part);
    if (cut == std::string_view::npos)
      break;
    pos = cut + std::string_view("<channel|>").size();
  }
  return Trim(result);
}

// ---- format_tool_response_block -------------------------------------------

void AppendToolResponseBlockText(std::string_view tool_name,
                                 std::string_view text, PromptText& out) {
  out += "<|tool_response>";
  out += "response:";
  out.AppendContent(tool_name);
  out += "{value:";
  out += kQuote;
  out.AppendContent(text);
  out += kQuote;
  out += "}";
  out += "<tool_response|>";
}

// ---- main loop --------------------------------------------------------------

std::optional<std::string> Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return std::nullopt;
}

}  // namespace

bool TemplateMatchesArtifact(std::string_view raw_template) {
  const auto digest = crypto::Sha256Hex(
      {reinterpret_cast<const std::uint8_t*>(raw_template.data()),
       raw_template.size()});
  return digest == kArtifactTemplateSha256;
}

std::optional<std::string> RenderGemma4Chat(
    const std::vector<ChatMessage>& messages,
    const std::vector<ChatTool>& tools, const ChatTemplateOptions& options,
    bool add_generation_prompt, std::string* error,
    std::vector<ContentSpan>* content_spans,
    std::vector<std::size_t>* image_offsets) {
  if (image_offsets != nullptr) {
    image_offsets->clear();
  }
  // Parse tool definitions up front: a template that must raise does so
  // before emitting any tool block.
  std::vector<json::Value> tool_values;
  tool_values.reserve(tools.size());
  for (const auto& tool : tools) {
    try {
      tool_values.push_back(json::parse(tool.definition_json));
    } catch (const std::exception& parse_failure) {
      return Fail(error, "gemma4 chat template: tool definition is not JSON: " +
                             std::string(parse_failure.what()));
    }
  }

  PromptText out{.text = {}, .spans = content_spans};
  out += "<bos>";

  const bool has_system =
      !messages.empty() &&
      (messages[0].role == "system" || messages[0].role == "developer");

  std::string prev_message_type;  // "" is the template's None
  std::size_t loop_start = 0;

  // System / tool-definitions block.
  if (options.enable_thinking || !tools.empty() || has_system) {
    out += kTurnOpen;
    out += "system\n";
    if (options.enable_thinking) {
      out += "<|think|>\n";
      prev_message_type = "think";
    }
    if (has_system) {
      out.AppendContent(Trim(messages[0].content));
      loop_start = 1;
    }
    if (!tools.empty()) {
      for (const auto& value : tool_values) {
        out += "<|tool>";
        if (const auto* function = value.find("function");
            function != nullptr) {
          AppendFunctionDeclaration(*function, out);
        }
        out += "<tool|>";
      }
      prev_message_type = "tool";
    }
    out += kTurnClose;
  }

  // Pre-scan: last user message index among loop messages.
  int last_user_index = -1;
  for (std::size_t i = loop_start; i < messages.size(); ++i) {
    if (messages[i].role == "user") {
      last_user_index = static_cast<int>(i);
    }
  }

  std::string prev_non_tool_role;
  for (std::size_t index = loop_start; index < messages.size(); ++index) {
    const ChatMessage& message = messages[index];
    if (message.role == "tool") {
      continue;  // Consumed by the owning assistant message's forward scan.
    }
    prev_message_type.clear();
    const bool is_model = message.role == "assistant";
    const std::string role = is_model ? std::string("model") : message.role;

    const bool continue_same_model_turn =
        is_model && prev_non_tool_role == "assistant";
    if (!continue_same_model_turn) {
      out += kTurnOpen;
      out += role;
      out += "\n";
    }

    const bool thinking_gate =
        static_cast<int>(index) > last_user_index ||
        (options.preserve_thinking && !message.tool_calls.empty());
    if (!message.reasoning_content.empty() && thinking_gate) {
      out += kThoughtOpen;
      out.AppendContent(message.reasoning_content);
      out += "\n<channel|>";
    }

    std::string captured =
        is_model ? StripThinking(message.content) : Trim(message.content);

    if (!message.image_offsets.empty()) {
      if (is_model) {
        return Fail(error, "image parts are not supported on model messages");
      }
      std::size_t previous = 0;
      for (const std::size_t offset : message.image_offsets) {
        if (offset < previous || offset > message.content.size()) {
          return Fail(error, "image part offset is outside the message");
        }
        previous = offset;
      }
    }

    if (is_model && !message.tool_calls.empty()) {
      out.AppendContent(captured);
    }

    bool tool_response_emitted = false;
    if (!message.tool_calls.empty()) {
      for (const auto& call : message.tool_calls) {
        if (!call.arguments_is_json_object) {
          return Fail(
              error,
              "chat_template: tool_calls[].function.arguments must be a "
              "JSON object (mapping), not a string. Deserialize arguments "
              "before passing to the template.");
        }
        out += "<|tool_call>call:";
        out.AppendContent(call.name);
        out += "{";
        if (!call.arguments_json.empty()) {
          try {
            const json::Value arguments = json::parse(call.arguments_json);
            if (arguments.is_object()) {
              bool first = true;
              for (const auto& [key, value] : SortedMembers(arguments)) {
                if (!first)
                  out += ",";
                first = false;
                out.AppendContent(key);
                out += ":";
                FormatArgument(*value, false, out);
              }
            } else if (!arguments.is_null()) {
              return Fail(
                  error,
                  "chat_template: tool_calls[].function.arguments must be a "
                  "JSON object (mapping), not a string. Deserialize arguments "
                  "before passing to the template.");
            }
          } catch (const std::exception&) {
            return Fail(
                error,
                "chat_template: tool_calls[].function.arguments must be a "
                "JSON object (mapping), not a string. Deserialize arguments "
                "before passing to the template.");
          }
        }
        out += "}<tool_call|>";
      }
      prev_message_type = "tool_call";
    }

    // The host supplies tool responses as consecutive OpenAI tool messages.
    if (!message.tool_calls.empty()) {
      for (std::size_t k = index + 1; k < messages.size(); ++k) {
        const ChatMessage& follow = messages[k];
        if (follow.role != "tool")
          break;
        std::string tool_name = follow.name.empty() ? "unknown" : follow.name;
        for (const auto& call : message.tool_calls) {
          if (!follow.tool_call_id.empty() && follow.tool_call_id == call.id) {
            tool_name = call.name;
          }
        }
        AppendToolResponseBlockText(tool_name, follow.content, out);
        for (std::size_t image = 0; image < follow.image_offsets.size();
             ++image) {
          if (image_offsets != nullptr) {
            image_offsets->push_back(out.text.size());
          }
          out += kImagePlaceholder;
        }
        tool_response_emitted = true;
        prev_message_type = "tool_response";
      }
    }

    bool has_content = false;
    if (!(is_model && !message.tool_calls.empty())) {
      if (message.image_offsets.empty()) {
        out.AppendContent(captured);
        has_content = !TrimView(captured).empty();
      } else {
        std::size_t cursor = 0;
        for (const std::size_t offset : message.image_offsets) {
          out.AppendContent(Trim(std::string_view(message.content)
                                     .substr(cursor, offset - cursor)));
          if (image_offsets != nullptr) {
            image_offsets->push_back(out.text.size());
          }
          out += kImagePlaceholder;
          cursor = offset;
        }
        out.AppendContent(
            Trim(std::string_view(message.content).substr(cursor)));
        has_content = true;
      }
    }

    // Next non-tool role after this message.
    std::string next_role;
    bool next_found = false;
    for (std::size_t j = index + 1; j < messages.size(); ++j) {
      if (messages[j].role != "tool") {
        next_role = messages[j].role;
        next_found = true;
        break;
      }
    }

    const bool continues_into_next =
        is_model && next_role == "assistant" &&
        (message.tool_calls.empty() || tool_response_emitted);

    if (prev_message_type == "tool_call" && !tool_response_emitted) {
      out += "<|tool_response>";
    } else if (continues_into_next) {
      // The next assistant message continues this model turn.
    } else if (!(tool_response_emitted && !has_content && !next_found)) {
      out += kTurnClose;
    }

    prev_non_tool_role = message.role;
  }

  if (add_generation_prompt) {
    if (prev_message_type != "tool_response" &&
        prev_message_type != "tool_call") {
      out += "<|turn>model\n";
    } else if (prev_message_type == "tool_response" &&
               options.enable_thinking) {
      out += kThoughtOpen;
    }
  }
  return std::move(out.text);
}

}  // namespace gufo::models::gemma4::e4b
