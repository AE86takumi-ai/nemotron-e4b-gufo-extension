#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

constexpr const char* kPrompt =
    "Repeat the following passage exactly, word for word, and do not add "
    "anything else:\n\n"
    "The history of computing is a long sequence of abstractions built on "
    "abstractions. Each layer hides the one below it, and each generation of "
    "engineers inherits a vocabulary that makes the previous layer look "
    "simple. The history of computing is a long sequence of abstractions "
    "built on abstractions. Each layer hides the one below it, and each "
    "generation of engineers inherits a vocabulary that makes the previous "
    "layer look simple.\n\nPassage:\n";

std::uint32_t Argmax(std::span<const float> row) {
  return static_cast<std::uint32_t>(std::max_element(row.begin(), row.end()) -
                                    row.begin());
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    const char* model_path = std::getenv("GUFO_GEMMA4_GGUF");
    const char* dflash_path = std::getenv("GUFO_GEMMA4_DFLASH");
    if (model_path == nullptr || dflash_path == nullptr) {
      std::exit(77);
    }
    g4::ModelOptions options;
    options.max_context = 2048;
    options.dflash_model_path = dflash_path;
    std::string error;
    auto model = g4::Model::Load(model_path, options, &error);
    Require(model != nullptr, "model load failed: " + error);
    Require(model->HasDflash(), "model did not load its DFlash drafter");
    auto session = model->CreateSession(2048, &error);
    Require(session != nullptr, "session creation failed: " + error);
    std::vector<gufo::ext::ChatMessage> messages;
    messages.emplace_back(gufo::ext::ChatRole::kUser, kPrompt);
    g4::ChatOptions chat;
    chat.enable_thinking = false;
    const auto rendered =
        g4::ChatTemplate::RenderNemotron(messages, {}, chat, &error);
    Require(rendered.has_value(), "chat render failed: " + error);
    const auto prompt = model->Tokenize(rendered->text);
    Require(prompt.size() > 16, "prompt tokenized too short");
    session->SetDflashCapture(true);
    const bool synced = session->Sync(prompt, &error);
    session->SetDflashCapture(false);
    Require(synced, "prefill failed: " + error);
    Require(session->DflashReady(),
            "DFlash context was not primed by the prompt prefill");

    const auto logits = session->Logits();
    Require(logits.size() == model->VocabSize(), "frontier logits");
    const auto anchor = static_cast<g4::TokenId>(Argmax(logits));
    std::vector<g4::TokenId> proposals;
    session->DraftDflash(anchor, 7, &proposals);
    Require(!proposals.empty(), "DFlash proposed no tokens");

    std::vector<g4::TokenId> eval;
    eval.push_back(anchor);
    eval.insert(eval.end(), proposals.begin(), proposals.end());
    std::vector<float> verified;
    session->SetDflashCapture(true);
    const bool evaluated = session->EvaluateAll(eval, &verified, &error);
    session->SetDflashCapture(false);
    Require(evaluated, "verification failed: " + error);
    const std::size_t vocab = model->VocabSize();
    Require(verified.size() == eval.size() * vocab, "verification logits");
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < proposals.size(); ++i) {
      const auto row =
          std::span<const float>(verified).subspan(i * vocab, vocab);
      const auto target = static_cast<g4::TokenId>(Argmax(row));
      std::cout << "draft " << i << ": proposal " << proposals[i] << " target "
                << target << " (" << model->TokenText(proposals[i]) << " vs "
                << model->TokenText(target) << ")\n";
      if (target != proposals[i]) {
        break;
      }
      ++accepted;
    }
    Require(accepted >= 1,
            "DFlash's first proposal did not match the target's greedy row");
    std::cout << "accepted " << accepted << " of " << proposals.size()
              << " drafts\n";
  });
}
