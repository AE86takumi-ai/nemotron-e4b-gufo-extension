#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::gemma4 {

bool ProbeGemma4Gguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "gemma4") {
    return false;
  }
  const auto ple =
      reader.GetMetadataUint32("gemma4.embedding_length_per_layer_input");
  const auto name = reader.GetMetadataString("general.name");
  return ple.value_or(0) != 0 && name.has_value() &&
         name->find("Nemotron") != std::string::npos;
}

bool ProbeGemma4(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path.string(), &error);
    return reader != nullptr && ProbeGemma4Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::gemma4
