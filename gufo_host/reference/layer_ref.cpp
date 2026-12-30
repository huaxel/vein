// Expected values for one or more leading layers from Gufo's scalar CPU
// reference (reference.cpp: written apart from the GPU kernels).
// layer_ref FIRST_SHARD LAYERS TOKENS.i32 OUT_PREFIX [f32|decode]
// Writes OUT_PREFIX.in.f32 (the residual entering layer 0) and
// OUT_PREFIX.out.f32 (after LAYERS layers), both [tokens][4][hidden].
// LAYERS must stop before the n-gram (PLE) layer.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace q = gufo::models::qwen4exp;

// Image positions: only read when a caller passes a RopeLayout, which text
// layers never do. The real one pulls in the tokenizer and image decoders.
namespace gufo::models::qwen::vision {
std::array<std::int32_t, 3> RopeLayout::Position(std::uint32_t) const { std::abort(); }
}  // namespace gufo::models::qwen::vision

static void Fail(const std::string& m) {
  std::fprintf(stderr, "layer_ref: %s\n", m.c_str());
  std::exit(1);
}

int main(int argc, char** argv) {
  if (argc < 5) Fail("usage");
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) Fail(error);
  auto weights = q::ModelWeights::Bind(*reader, &error);
  if (!weights) Fail(error);
  std::ifstream f(argv[3], std::ios::binary | std::ios::ate);
  if (!f) Fail("cannot open tokens");
  const auto end = f.tellg();
  if (end < 0 || end % 4 != 0) Fail("tokens size is not a multiple of 4");
  std::vector<std::int32_t> tokens(static_cast<std::size_t>(end) / 4);
  if (tokens.empty()) Fail("no tokens");
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * 4)))
    Fail("tokens");
  char* layers_end = nullptr;
  const unsigned long layers_value = std::strtoul(argv[2], &layers_end, 10);
  if (layers_end == argv[2] || *layers_end != '\0' || layers_value > UINT32_MAX)
    Fail("invalid layer count");
  const auto layers = static_cast<std::uint32_t>(layers_value);
  auto& c = weights->config;
  std::printf("eps=%.9g hidden=%u hc=%u rank=%u kheads=%u vheads=%u dim=%u experts=%u/%u ff=%u ple_layer=%d linear0=%d\n",
              static_cast<double>(c.rms_eps), c.hidden_size, c.hc_count, c.hc_low_rank,
              c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim, c.num_experts_used, c.num_experts,
              c.expert_ff, c.ple_layer, c.IsLinearLayer(0) ? 1 : 0);
  if (c.ple_layer >= 0 && layers > static_cast<std::uint32_t>(c.ple_layer)) Fail("stops before PLE");
  const auto storage = argc > 5 && std::strcmp(argv[5], "decode") == 0
                           ? q::ReferenceModel::Storage::kDecode
                           : q::ReferenceModel::Storage::kFloat32;
  for (const std::uint32_t n : {0U, layers}) {
    c.num_layers = n;
    q::ReferenceModel model(*weights, nullptr, static_cast<std::uint32_t>(tokens.size()), storage);
    std::vector<float> res(c.HcDim());
    std::ofstream out(std::string(argv[4]) + (n == 0 ? ".in.f32" : ".out.f32"), std::ios::binary);
    for (const auto t : tokens) {
      if (!model.Step(t, {}, res, &error)) Fail(error);
      out.write(reinterpret_cast<const char*>(res.data()), static_cast<std::streamsize>(res.size() * 4));
      if (!out) Fail("write");
    }
    if (!out) Fail("write");
  }
}
