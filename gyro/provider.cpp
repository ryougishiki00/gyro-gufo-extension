// The single Gyro-M text provider. It registers Gufo's Flash-Next runner with
// the thin extension's WeightSource and Stages; the runner, executor, KV
// cache, sampling, tokenizer, vision and drafting are all Gufo's.
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <gufo/ext/families/qwen/models/flash_next/runner.hpp>
#include <gufo/ext/generated/flash_next_gyro_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "gyro/stages.hpp"
#include "gyro/weight_source.hpp"

namespace {

namespace gyro = gufo::ext::flash_next_gyro;
namespace generated = gufo::ext::generated::extension_flash_next_gyro;

std::shared_ptr<gufo::ext::TextModelRunner> Create(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return gufo::models::qwen38_flash_next::CreateQwenFlashNextTextRunner(
      options, gyro::CreateGyroStages(), gyro::CreateGyroWeightSource(), error);
}

std::optional<gufo::sampling::TextSamplingDefaults> SamplingDefaults(
    const gufo::core::GgufReader&) {
  return gufo::sampling::PresetDefaults(
      gufo::sampling::TextModelPreset::kQwen38);
}

}  // namespace

void flash_next_gyro_gyro_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      generated::kProvider_flash_next_gyro_m);
  gufo::ext::TextProvider text;
  text.id = "flash-next-gyro-m";
  text.probe = &gyro::ProbeFlashNextGyro;
  text.probe_gguf = &gyro::ProbeFlashNextGyroGguf;
  text.create = &Create;
  text.sampling_defaults = &SamplingDefaults;
  // TQ2_T expert rows are this extension's storage layout: core maps them
  // without sizing them, and the trellis kernels read them directly.
  text.accepts_unsized_tensors = true;
  text.speculative_defaults = {
      {.backend = "mtp",
       .max_draft_tokens = 7,
       .min_draft_tokens = 1,
       .draft_policy = {},
       .draft_policies = {}}};
  registry.AddTextProvider(std::move(text));
}
