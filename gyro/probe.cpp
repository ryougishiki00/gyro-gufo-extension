#include "gyro/probe.hpp"

#include <charconv>
#include <filesystem>
#include <functional>
#include <string>

#include "gyro/tq_types.hpp"

namespace gufo::ext::flash_next_gyro {
namespace {

using ::gufo::core::GgufReader;

bool FlashNextTrunk(const GgufReader& reader, std::uint32_t* trunk_layers) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (architecture != "qwen4exp") {
    return false;
  }
  const auto block_count = reader.GetMetadataUint32("qwen4exp.block_count");
  if (!block_count) {
    return false;
  }
  const auto nextn_layers =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (nextn_layers >= *block_count) {
    return false;
  }
  *trunk_layers = *block_count - nextn_layers;
  return true;
}

/// Calls `visit` for each routed-expert weight the trunk binds: gate, up and
/// down of every trunk layer. Appended MTP layers are not part of the trunk.
void ForExpertTensors(
    const GgufReader& reader, std::uint32_t trunk_layers,
    const std::function<void(const ::gufo::core::GgufTensorInfo&)>& visit) {
  for (const auto& tensor : reader.GetTensors()) {
    auto name = tensor.name;
    if (!name.starts_with("blk.")) {
      continue;
    }
    name.remove_prefix(4);
    std::uint32_t layer = 0;
    const auto [end, error] =
        std::from_chars(name.data(), name.data() + name.size(), layer);
    if (error != std::errc{} || layer >= trunk_layers ||
        (name.starts_with('0') && end != name.data() + 1)) {
      continue;
    }
    name.remove_prefix(static_cast<std::size_t>(end - name.data()));
    if (name != ".ffn_gate_exps.weight" && name != ".ffn_up_exps.weight" &&
        name != ".ffn_down_exps.weight") {
      continue;
    }
    visit(tensor);
  }
}

}  // namespace

std::unique_ptr<GgufReader> OpenGyroModel(std::string_view model_root,
                                          std::string* error) {
  std::error_code ec;
  const std::filesystem::path path(model_root);
  if (!std::filesystem::is_regular_file(path, ec)) {
    if (error != nullptr)
      *error = "not a regular file: " + std::string(model_root);
    return nullptr;
  }
  return GgufReader::OpenFile(path.string(), error,
                              {.allow_unsized_tensors = true});
}

bool ProbeFlashNextGyroGguf(const GgufReader& reader) {
  std::uint32_t trunk_layers = 0;
  if (!FlashNextTrunk(reader, &trunk_layers)) {
    return false;
  }
  std::size_t experts = 0;
  std::size_t trellis = 0;
  ForExpertTensors(reader, trunk_layers, [&](const auto& t) {
    ++experts;
    if (IsTQ2T(t.type)) {
      ++trellis;
    }
  });
  return experts != 0 && trellis == experts;
}

bool ProbeFlashNextGyro(std::string_view model_root) {
  std::string error;
  auto reader = OpenGyroModel(model_root, &error);
  return reader != nullptr && ProbeFlashNextGyroGguf(*reader);
}

}  // namespace gufo::ext::flash_next_gyro
