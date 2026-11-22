// A Q8_0 K/V cache must not change what the model decides. Quantization
// perturbs logits by fractions of a nat; whole tokens moving means the
// dispatch around the cache is wrong. Two bugs of that shape lived in the
// executor and neither is visible to a kernel-level check, because both are
// routing decisions: wide batches return straight from the attention split
// with the sigmoid output gate folded into WMMA (the Q8_0 route sends those
// rows through the per-token kernel and must gate them afterwards), and a
// chunk that starts after a checkpoint split must pass its first row as the
// kernel's row offset. This compares a real prefill's logits between the two
// caches, at lengths that cross the lazy commit window and the splits.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/mem/account.hpp"
#include "model/engine.hpp"

namespace qfn = gufo::gyro;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::int32_t> Prompt(const qfn::Model& model, std::size_t tokens,
                                 const std::string& question) {
  const auto pattern = model.Tokenize(
      "Explain how a paged cache commits memory on demand and why an output "
      "gate changes a residual stream. ");
  Require(!pattern.empty(), "empty prompt pattern");
  const auto tail = model.Tokenize(question);
  Require(tail.size() < tokens, "prompt question longer than the filler");
  std::vector<std::int32_t> prompt(tokens);
  for (std::size_t i = 0; i < tokens - tail.size(); ++i)
    prompt[i] = pattern[i % pattern.size()];
  std::copy(tail.begin(), tail.end(), prompt.begin() + (tokens - tail.size()));
  return prompt;
}

struct Trace {
  std::vector<float> prefill;
  std::vector<std::vector<float>> steps;
  std::size_t committed{0};
  std::size_t allocated{0};
};

Trace Run(const std::shared_ptr<qfn::Model>& model,
          const std::vector<std::int32_t>& prompt,
          const std::vector<std::int32_t>& follow, std::string& error) {
  const auto mode = model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                                    : gufo::core::SessionMode::kAutoregressive;
  auto session = model->CreateSession(mode, 262144, &error);
  Require(session != nullptr, error);
  Trace trace;
  trace.committed = session->StateAccount()->mapped_bytes();
  trace.allocated = session->AllocatedBytes();
  Require(session->Sync(prompt, &error), error);
  trace.prefill.assign(session->Logits().begin(), session->Logits().end());
  // Both caches replay the same fed tokens, so any divergence is the cache
  // path and not a drifting greedy trajectory.
  for (const auto token : follow) {
    Require(session->Evaluate(token, &error), error);
    trace.steps.emplace_back(session->Logits().begin(),
                             session->Logits().end());
  }
  return trace;
}

std::size_t Top1(const std::vector<float>& logits) {
  return std::distance(logits.begin(),
                       std::max_element(logits.begin(), logits.end()));
}

/// softmax in double, then the KL divergence of `actual` from `expected`.
double Divergence(const std::vector<float>& expected,
                  const std::vector<float>& actual) {
  Require(expected.size() == actual.size(), "logit width differs");
  double sum_p = 0.0, sum_q = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    sum_p += std::exp(static_cast<double>(expected[i]));
    sum_q += std::exp(static_cast<double>(actual[i]));
  }
  double kl = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double p = std::exp(static_cast<double>(expected[i])) / sum_p;
    if (p <= 0.0)
      continue;
    const double q = std::exp(static_cast<double>(actual[i])) / sum_q;
    Require(q > 0.0, "quantized cache zeroed a token the f16 cache proposed");
    kl += p * std::log(p / q);
  }
  return kl;
}

void Compare(const char* what, const Trace& wide, const Trace& narrow) {
  Require(Top1(wide.prefill) == Top1(narrow.prefill),
          std::string(what) + ": the Q8_0 cache chose a different token");
  const double kl = Divergence(wide.prefill, narrow.prefill);
  std::cout << what << " prefill: KL " << kl << " nats, top-1 "
            << Top1(wide.prefill) << ", steps " << narrow.steps.size() << '\n';
  Require(kl < 0.05, std::string(what) + ": prefill distribution moved");
  Require(wide.steps.size() == narrow.steps.size(), "step count differs");
  for (std::size_t i = 0; i < wide.steps.size(); ++i) {
    Require(Top1(wide.steps[i]) == Top1(narrow.steps[i]),
            std::string(what) + ": decode step " + std::to_string(i) +
                " chose a different token");
    // A decode step reads the whole quantized history, so its residual noise
    // is larger than the prefill's; the strict assertion above is the one
    // that catches a dropped gate or a shifted slice.
    const double step_kl = Divergence(wide.steps[i], narrow.steps[i]);
    std::cout << what << " step " << i << ": KL " << step_kl << " nats\n";
    Require(step_kl < 0.3,
            std::string(what) + ": decode step " + std::to_string(i) +
                " distribution moved");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: q8_prefill_test --model FIRST.gguf --mtp-model "
                 "MTP.gguf\n";
    return 77;
  }
  try {
    std::string error;
    const std::string question =
        "Question: what is 39+53? Answer with the number only.";
    qfn::ModelOptions options{
        .max_context = 262144,
        .mtp_model_path = argv[4],
        .max_draft_tokens = 7,
        .decode_concurrency = 1,
    };
    Trace wide_short, wide_long;
    std::size_t wide_committed{0};
    std::vector<std::int32_t> follow;
    {
      auto model = qfn::Model::Load(argv[2], options, &error);
      Require(model != nullptr, error);
      const auto short_prompt = Prompt(*model, 1200, question);
      const auto long_prompt = Prompt(*model, 20000, question);
      const Trace first_short = Run(model, short_prompt, {}, error);
      const Trace first_long = Run(model, long_prompt, {}, error);
      follow = {static_cast<std::int32_t>(Top1(first_short.prefill)),
                static_cast<std::int32_t>(Top1(first_long.prefill))};
      wide_short = Run(model, short_prompt, follow, error);
      wide_long = Run(model, long_prompt, follow, error);
      wide_committed = wide_long.committed;
    }

    options.kv_q8 = true;
    auto model = qfn::Model::Load(argv[2], options, &error);
    Require(model != nullptr, error);
    const Trace narrow_short = Run(model, Prompt(*model, 1200, question),
                                   follow, error);
    const Trace narrow_long = Run(model, Prompt(*model, 20000, question),
                                  follow, error);

    Compare("short prefill", wide_short, narrow_short);
    Compare("long prefill", wide_long, narrow_long);

    // The point of the cache: the same lazy window costs less per row, and
    // both the committed pages and the reserved window shrink.
    Require(narrow_long.allocated < wide_long.allocated,
            "Q8_0 did not shrink the reserved window");
    Require(narrow_short.committed < wide_short.committed,
            "Q8_0 committed at least as much as the f16 cache");
    Require(narrow_long.committed < wide_committed,
            "Q8_0 did not reduce the committed cache of a long prompt");
    std::cout << "committed at 20000 tokens: f16 "
              << wide_committed / (1 << 20) << " MiB, q8 "
              << narrow_long.committed / (1 << 20) << " MiB; reserved window "
              << wide_long.allocated / (1 << 20) << " MiB -> "
              << narrow_long.allocated / (1 << 20) << " MiB\n";
    std::cout << "q8 prefill matches f16: same tokens, KL under 0.05 nats\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "q8_prefill_test failed: " << e.what() << '\n';
    return 1;
  }
}
