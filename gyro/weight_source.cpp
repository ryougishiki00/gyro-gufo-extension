#include "gyro/weight_source.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include <gufo/ext/families/qwen/models/flash_next/ngram.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_identity.hpp>

#include "gyro/probe.hpp"
#include "gyro/tq_types.hpp"
#include "gyro/weights.hpp"

namespace gufo::ext::flash_next_gyro {
namespace {

namespace fn = ::gufo::ext::qwen::qwen4exp;
using ::gufo::core::GgufMappedRegion;
using ::gufo::core::GgufReader;
using ::gufo::models::qwen4exp::Config;
using ::gufo::models::qwen4exp::ModelWeights;
using ::gufo::models::qwen4exp::MtpWeights;
using ::gufo::models::qwen4exp::NgramTable;
using ::gufo::models::qwen4exp::TensorRef;

class GyroWeightSource final : public fn::WeightSource {
public:
  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    return ProbeFlashNextGyro(model_path);
  }

  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& model_path) const override {
    std::string error;
    auto reader = OpenGyroModel(model_path, &error);
    if (!reader)
      return 0;
    return reader->GetMetadataUint32("qwen4exp.context_length").value_or(0);
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    reader_ = OpenGyroModel(model_path, error);
    if (!reader_)
      return false;
    if (!mtp_path.empty()) {
      mtp_reader_ = GgufReader::OpenFile(mtp_path, error);
      if (!mtp_reader_) {
        reader_.reset();
        return false;
      }
    } else {
      mtp_reader_.reset();
    }
    state_ = std::make_unique<BindState>();
    return true;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    if (reader_ == nullptr || state_ == nullptr) {
      if (error != nullptr)
        *error = "the Gyro weight source was not opened";
      return false;
    }
    auto bound = BindGyroTrunk(*reader_, state_.get(), error);
    if (!bound)
      return false;
    *weights = std::move(*bound);
    return true;
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    if (mtp_reader_ == nullptr) {
      if (error != nullptr)
        *error = "no MTP draft model was opened";
      return false;
    }
    auto bound = BindGyroMtp(*mtp_reader_, trunk, error);
    if (!bound)
      return false;
    *mtp = std::move(*bound);
    return true;
  }

  std::unique_ptr<::gufo::tokenization::QwenTokenizer> Tokenizer(
      const Config&, std::string* error) override {
    return ::gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
  }

  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    if (weights.config.ple_layer < 0 || reader_ == nullptr)
      return nullptr;
    const auto& t = weights.ple_table;
    const auto regions = reader_->GetMappedRegions();
    if (t.shard >= regions.size()) {
      if (error != nullptr)
        *error = "PLE table shard is missing from the Gyro artifact";
      return nullptr;
    }
    return NgramTable::Open(regions[t.shard].file_descriptor, t.file_offset,
                            t.rows, weights.config.ple_head_dim, t.type, error);
  }

  [[nodiscard]] std::span<const GgufMappedRegion> Regions(bool mtp) const override {
    if (mtp)
      return mtp_reader_ ? mtp_reader_->GetMappedRegions()
                         : std::span<const GgufMappedRegion>{};
    return reader_ ? reader_->GetMappedRegions()
                   : std::span<const GgufMappedRegion>{};
  }

  [[nodiscard]] std::string Identity() const override {
    if (reader_ == nullptr)
      return {};
    try {
      return ::gufo::core::GgufIdentityHex(*reader_);
    } catch (const std::exception&) {
      return {};
    }
  }

  fn::Tensor Upload(const TensorRef& t, const fn::UploadHint& hint,
                    fn::UploadContext& up) override {
    (void)hint;
    const auto* format = FormatOf(t.format_state);
    if (format == nullptr || !IsGyro(t.type)) {
      up.Fail("tensor " + std::string(t.name) + " has no Gyro format");
      return {};
    }
    const std::size_t size = GyroBytes(t);
    if (size == 0) {
      up.Fail("tensor " + std::string(t.name) + " has no Gyro row size");
      return {};
    }
    constexpr std::size_t kTailMargin = 4096;
    void* device = nullptr;
    if (!up.Allocate(&device, size + kTailMargin)) {
      up.Fail("device allocation failed for " + std::string(t.name));
      return {};
    }
    if (up.Measuring()) {
      return {};
    }
    if (t.shard >= Regions(false).size() ||
        !up.CopyFromRegion(t.shard, t.file_offset, size, device)) {
      up.Fail("upload failed for " + std::string(t.name));
      return {};
    }
    if (!up.Finish()) {
      up.Fail("upload failed for " + std::string(t.name));
      return {};
    }
    // No GGUF kernel reads kI32; only the Gyro stages do.
    return fn::Tensor(device, core::GgmlType::kI32,
                      static_cast<std::uint32_t>(t.cols),
                      static_cast<std::uint32_t>(t.rows),
                      static_cast<std::uint32_t>(t.experts), format);
  }

  [[nodiscard]] std::string ModelName() const override {
    if (reader_ != nullptr) {
      const auto name = reader_->GetMetadataString("general.name");
      if (name.has_value() && !name->empty())
        return std::string(*name);
    }
    return "Qwen3.8 Flash-Next Gyro-M";
  }

private:
  std::unique_ptr<GgufReader> reader_;
  std::unique_ptr<GgufReader> mtp_reader_;
  std::unique_ptr<BindState> state_;
};

}  // namespace

std::unique_ptr<fn::WeightSource> CreateGyroWeightSource() {
  return std::make_unique<GyroWeightSource>();
}

}  // namespace gufo::ext::flash_next_gyro
