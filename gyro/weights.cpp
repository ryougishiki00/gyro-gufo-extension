// Upstream src/models/qwen38_flash_next/weights.cpp with the Gyro delta:
// TQ2_T is accepted for exactly the three routed expert tensors of every
// layer, its reserved bytes come from tq_row_bytes(144, elements), and an
// extension-owned descriptor carries the per-tensor Hadamard sign pointer.
#include "gyro/weights.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gyro/tq_types.hpp"

namespace gufo::ext::flash_next_gyro {
namespace {

using core::GgmlType;
namespace gyro = gufo::ext::flash_next_gyro;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats the runtime decodes. Unknown types get a
/// zero block, which every validation below rejects. TQ2_T is handled only
/// by the explicit Gyro path in Binder::Get.
[[nodiscard]] Format StorageOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

/// Only these three names may carry the Gyro encoding, and only in a trunk
/// layer ("blk.N."). The MTP sidecar stays a plain GGUF.
[[nodiscard]] bool ExpertRole(std::string_view name, Role* role) noexcept {
  constexpr std::string_view kGate = ".ffn_gate_exps.weight";
  constexpr std::string_view kUp = ".ffn_up_exps.weight";
  constexpr std::string_view kDown = ".ffn_down_exps.weight";
  if (!name.starts_with("blk."))
    return false;
  if (name.ends_with(kGate)) {
    *role = Role::kGate;
    return true;
  }
  if (name.ends_with(kUp)) {
    *role = Role::kUp;
    return true;
  }
  if (name.ends_with(kDown)) {
    *role = Role::kDown;
    return true;
  }
  return false;
}

struct Binder {
  const GgufReader& reader;
  BindState* state;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, std::initializer_list<GgmlType> types,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    Role role{};
    const bool gyro = IsGyro(info->type) && ExpertRole(info->name, &role);
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format =
        gyro ? Format{static_cast<std::uint32_t>(kBlock),
                      static_cast<std::uint32_t>(tq_block_bytes(TypeId(info->type)))}
             : StorageOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    if (gyro) {
      // The public TensorRef::RowBytes() only knows upstream formats, so the
      // size check below uses the vendored codec, and the upload uses this
      // descriptor. No other binding path accepts a TQ2_T tensor.
      if (state == nullptr) {
        Fail("no Gyro state for tensor " + name);
        return TensorRef{};
      }
      TqFormat& fmt = state->formats.emplace_back();
      fmt.width = static_cast<std::uint32_t>(cols);
      fmt.experts = static_cast<std::uint32_t>(experts);
      fmt.row_bytes =
          ::gufo::ext::flash_next_gyro::EncodedSizeBytes(info->type, static_cast<std::uint64_t>(cols));
      fmt.role = role;
      fmt.tqp_k = static_cast<std::uint8_t>(TqpK(info->type));
      t.format_state = &fmt;
    }
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const std::size_t size = gyro
                                 ? ::gufo::ext::flash_next_gyro::EncodedSizeBytes(info->type, cols * rows * experts)
                                 : t.SizeBytes();
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = size != 0 && size <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    m.down =
        Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1,
            {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32});
    m.up =
        Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1,
            {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32});
    if (with_inject) {
      m.inject = Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1,
                     {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kBF16});
    }
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    const auto dense = {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                        GgmlType::kF32};
    const auto experts = {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
                          GgmlType::kQ5_1, GgmlType::kQ8_0, kTQ2T, kTQP5,
                          kTQP6, kTQP7};

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      l.ssm_qkv =
          Get(p + "attn_qkv.weight", hidden, c.SsmConvChannels(), 1, dense);
      l.ssm_gate =
          Get(p + "attn_gate.weight", hidden, c.SsmValueDim(), 1, dense);
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                          c.SsmConvChannels(), 1, {GgmlType::kF32});
      l.ssm_alpha = Get(p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, 1,
                        {GgmlType::kF32, GgmlType::kBF16, GgmlType::kQ8_0});
      l.ssm_beta = Get(p + "ssm_beta.weight", hidden, c.ssm_num_v_heads, 1,
                       {GgmlType::kF32, GgmlType::kBF16, GgmlType::kQ8_0});
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out = Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, dense);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, dense);
      l.attn_k = Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_v = Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_out =
          Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1, dense);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, dense);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, dense);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32});
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32});
    l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts);
    l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                        c.num_experts, experts);
    l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                          c.num_experts, experts);
    l.shexp_gate_inp =
        Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1, {GgmlType::kF32});
    l.shexp_gate =
        Get(p + "ffn_gate_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_up =
        Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_down =
        Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden, 1, dense);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    return l;
  }
};

/// Integer array metadata, signed or unsigned.
std::vector<std::int64_t> IntArray(const GgufReader& reader,
                                   std::string_view key) {
  const auto* meta = reader.FindMetadata(key);
  if (meta == nullptr) {
    return {};
  }
  if (const auto* p = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    return *p;
  }
  if (const auto* p = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    return {p->begin(), p->end()};
  }
  return {};
}

/// The Gyro rotation (format spec section 8), or empty when the artifact
/// stores no rotated tensor. Only the explicit-sign, 128-wide, normalized
/// Sylvester-Walsh-Hadamard transform over the reduction axis is accepted.
bool BindHadamard(const GgufReader& reader, const Config& c, Binder& b,
                  RotationState* out) {
  if (reader.FindMetadata("prism.hadamard.version") == nullptr) {
    return true;
  }
  const auto text = [&](std::string_view key) {
    return reader.GetMetadataString(key).value_or("");
  };
  if (reader.GetMetadataUint32("prism.hadamard.version") != 1U ||
      reader.GetMetadataUint32("prism.hadamard.block_size") !=
          RotationState::kBlock ||
      text("prism.hadamard.transform") !=
          "normalized-sylvester-walsh-hadamard" ||
      text("prism.hadamard.axis") != "input-last-dimension" ||
      text("prism.hadamard.sign_mode") != "explicit") {
    b.Fail("unsupported prism.hadamard rotation");
    return false;
  }
  const auto widths = IntArray(reader, "prism.hadamard.sign_widths");
  const auto values = IntArray(reader, "prism.hadamard.sign_values");
  std::size_t offset = 0;
  for (const std::int64_t width : widths) {
    const auto len = static_cast<std::size_t>(std::max<std::int64_t>(width, 0));
    if (len == 0 || len % RotationState::kBlock != 0 ||
        values.size() - offset < len) {
      b.Fail("malformed prism.hadamard sign vectors");
      return false;
    }
    auto* dst = len == c.hidden_size ? &out->hidden
                : len == c.expert_ff ? &out->expert
                                     : nullptr;
    if (dst == nullptr || !dst->empty()) {
      b.Fail("unexpected prism.hadamard sign width " + std::to_string(len));
      return false;
    }
    dst->resize(len);
    for (std::size_t j = 0; j < len; ++j) {
      const std::int64_t v = values[offset + j];
      if (v != 1 && v != -1) {
        b.Fail("prism.hadamard signs must be +1 or -1");
        return false;
      }
      (*dst)[j] = static_cast<float>(v);
    }
    offset += len;
  }
  if (offset != values.size()) {
    b.Fail("malformed prism.hadamard sign vectors");
    return false;
  }
  for (const auto name : reader.GetMetadataStringArray(
           "prism.hadamard.weight_names")) {
    out->names.emplace_back(name);
  }
  return true;
}

/// Points the bound expert descriptors at the rotation for their width.
void ApplyRotation(const RotationState& rotation, TensorRef& t, Binder& b,
                   std::size_t* bound) {
  if (t.empty()) {
    return;
  }
  const bool listed =
      std::find(rotation.names.begin(), rotation.names.end(), t.name) !=
      rotation.names.end();
  if (!listed) {
    return;
  }
  ++*bound;
  auto* fmt = const_cast<TqFormat*>(gyro::FormatOf(t.format_state));
  fmt->signs = rotation.For(static_cast<std::uint32_t>(t.cols));
  if (!IsGyro(t.type) || fmt->signs == nullptr) {
    b.Fail("rotated tensor " + std::string(t.name) +
           " has no matching Gyro kernel or sign vector");
  }
}

}  // namespace

std::size_t GyroBytes(const TensorRef& t) noexcept {
  const auto* fmt = FormatOf(t.format_state);
  if (fmt == nullptr || !IsGyro(t.type))
    return 0;
  return fmt->row_bytes * static_cast<std::size_t>(t.rows) *
         static_cast<std::size_t>(t.experts);
}

std::optional<ModelWeights> BindGyroTrunk(const GgufReader& reader,
                                          BindState* state,
                                          std::string* error) {
  if (state == nullptr) {
    if (error != nullptr)
      *error = "the Gyro weight source has no bind state";
    return std::nullopt;
  }
  auto config = Config::FromGguf(reader, true, error);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, state, error};
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;
  const auto dense = {GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kBF16,
                      GgmlType::kF16, GgmlType::kF32};

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return std::nullopt;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
  }
  w.token_embd =
      b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1, dense);
  w.output =
      b.Get("output.weight", c.hidden_size, c.vocab_size, 1, dense, false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    // The converter may pad the table beyond the hashed range, so take the
    // row count from the file and only check that it covers every head.
    const auto* info = reader.FindTensor("per_layer_token_embd.weight");
    const std::uint64_t rows = info != nullptr && info->dimensions.size() == 2
                                   ? info->dimensions[1]
                                   : 0;
    if (rows < c.ple_rows) {
      b.Fail("per_layer_token_embd.weight is missing or too short");
    } else {
      w.ple_table =
          b.Get("per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
                {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16});
    }
  }
  if (!BindHadamard(reader, c, b, &state->rotation)) {
    return std::nullopt;
  }
  std::size_t rotated_bound = 0;
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    LayerWeights l =
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false);
    ApplyRotation(state->rotation, l.ffn_gate_exps, b, &rotated_bound);
    ApplyRotation(state->rotation, l.ffn_up_exps, b, &rotated_bound);
    ApplyRotation(state->rotation, l.ffn_down_exps, b, &rotated_bound);
    w.layers.push_back(std::move(l));
  }
  // A listed tensor this runtime does not bind would run unrotated.
  if (b.ok && rotated_bound != state->rotation.names.size()) {
    b.Fail(
        "prism.hadamard.weight_names lists tensors other than the routed "
        "experts");
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

std::optional<MtpWeights> BindGyroMtp(const GgufReader& reader,
                                      const Config& trunk,
                                      std::string* error) {
  // The separate shared MTP draft is a plain Q8_0 GGUF: upstream's binder is
  // reused unchanged. Gufo owns drafting and the draft's projections.
  return MtpWeights::Bind(reader, trunk, error);
}

}  // namespace gufo::ext::flash_next_gyro
