#include <chrono>
#include <gufo/ext/generated/nemotron_e4b_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

namespace gufo::models::gemma4 {

int RunGemma4Bench(const ext::TextBenchOptions& options,
                   const std::shared_ptr<const core::GgufReader>& reader,
                   std::chrono::steady_clock::time_point load_start);
int RunGemma4Prompt(const ext::TextPromptOptions& options,
                    const core::GgufReader& reader,
                    std::chrono::steady_clock::time_point load_start);
int RunGemma4Chat(const ext::TextPromptOptions& options,
                  const core::GgufReader& reader,
                  std::chrono::steady_clock::time_point load_start);

}  // namespace gufo::models::gemma4

void nemotron_e4b_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_nemotron_e4b::kProvider_nemotron_e4b);
  registry.AddTextProvider({
      .id = "nemotron-e4b",
      .probe = &gufo::models::gemma4::ProbeGemma4,
      .probe_gguf = &gufo::models::gemma4::ProbeGemma4Gguf,
      .create = &gufo::models::gemma4::CreateGemma4TextRunner,
      .bench_driver = &gufo::models::gemma4::RunGemma4Bench,
      .prompt_driver = &gufo::models::gemma4::RunGemma4Prompt,
      .chat_driver = &gufo::models::gemma4::RunGemma4Chat,
      .sampling_defaults = &gufo::models::gemma4::ProbeSamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 1,
                                .draft_policy = "calibrated"}},
  });
}
