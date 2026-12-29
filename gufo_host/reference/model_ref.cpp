// Residual after every layer, and the logits, from Gufo's scalar CPU reference,
// for every `stride`-th token (positions stride-1, 2*stride-1, ...; default 64).
// model_ref FIRST_SHARD TOKENS.i32 OUT_PREFIX [f32|decode] [layers] [stride]
// OUT_PREFIX.res.f32:    [sample][layer 0..L][4 * hidden]; layer 0 is the input
// OUT_PREFIX.logits.f32: [sample][vocab]
// The model is causal, so a prefix of the tokens gives a prefix of the output.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/vision/prompt.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
// Step() only returns the last residual. This walks the same private methods
// in Step's order; `check` compares the walk with Step itself.
#define private public
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#undef private

namespace q = gufo::models::qwen4exp;
namespace gufo::models::qwen::vision {
std::array<std::int32_t, 3> RopeLayout::Position(std::uint32_t) const { std::abort(); }
}  // namespace gufo::models::qwen::vision

static void Fail(const std::string& m) {
  std::fprintf(stderr, "model_ref: %s\n", m.c_str());
  std::exit(1);
}

int main(int argc, char** argv) {
  if (argc < 4) Fail("usage");
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) Fail(error);
  auto w = q::ModelWeights::Bind(*reader, &error);
  if (!w) Fail(error);
  auto& c = w->config;
  if (argc > 5) {
    char* layers_end = nullptr;
    const unsigned long layers = std::strtoul(argv[5], &layers_end, 10);
    if (layers_end == argv[5] || *layers_end != '\0' || layers > UINT32_MAX)
      Fail("invalid layer count");
    c.num_layers = static_cast<std::uint32_t>(layers);
  }
  std::uint32_t stride = 64;
  if (argc > 6) {
    char* stride_end = nullptr;
    const unsigned long value = std::strtoul(argv[6], &stride_end, 10);
    if (stride_end == argv[6] || *stride_end != '\0' || value == 0 || value > UINT32_MAX)
      Fail("invalid stride");
    stride = static_cast<std::uint32_t>(value);
  }
  const auto& t = w->ple_table;
  auto ngram = q::NgramTable::Open(reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
                                   t.rows, c.ple_head_dim, t.type, &error);
  if (!ngram) Fail(error);
  std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
  if (!f) Fail("cannot open tokens");
  const auto end = f.tellg();
  if (end < 0 || end % 4 != 0) Fail("tokens size is not a multiple of 4");
  std::vector<std::int32_t> tokens(static_cast<std::size_t>(end) / 4);
  if (tokens.empty()) Fail("no tokens");
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * 4)))
    Fail("tokens");
  const bool decode = argc > 4 && std::strcmp(argv[4], "decode") == 0;
  const auto storage =
      decode ? q::ReferenceModel::Storage::kDecode : q::ReferenceModel::Storage::kFloat32;
  const auto n = static_cast<std::uint32_t>(tokens.size());
  q::ReferenceModel m(*w, ngram.get(), n, storage);
  const bool check = std::getenv("CHECK") != nullptr;
  std::unique_ptr<q::ReferenceModel> step;
  if (check) step = std::make_unique<q::ReferenceModel>(*w, ngram.get(), n, storage);
  std::ofstream res_out(std::string(argv[3]) + ".res.f32", std::ios::binary);
  std::ofstream logit_out(std::string(argv[3]) + ".logits.f32", std::ios::binary);
  if (!res_out || !logit_out) Fail("cannot open outputs");
  const std::size_t hid = c.hidden_size, hc = c.HcDim();
  std::vector<float> res(hc), mixed(hid), inject(c.hc_count), block(hid), logits(c.vocab_size), other(hc);
  for (std::uint32_t pos = 0; pos < n; ++pos) {
    const bool sample = check || pos % stride == stride - 1;
    q::cpu::DequantizeRow(w->token_embd, 0, static_cast<std::uint64_t>(tokens[pos]), res.data());
    for (std::uint32_t s = 1; s < c.hc_count; ++s) std::copy_n(res.begin(), hid, res.begin() + s * hid);
    const auto dump = [&](std::ofstream& o, const std::vector<float>& v) {
      o.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    };
    if (sample) dump(res_out, res);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      const auto& l = w->layers[il];
      if (c.IsPleLayer(il) && !m.Ple(l, tokens[pos], res, &error)) Fail(error);
      m.HcMix(l.hc_attn, res, mixed, inject);
      if (l.linear) m.LinearAttention(l, m.linear_[il], mixed, block);
      else m.Attention(l, m.attention_[il], mixed, pos, block);
      m.HcCombine(res, block, inject);
      m.HcMix(l.hc_ffn, res, mixed, inject);
      m.Moe(l, mixed, block);
      m.HcCombine(res, block, inject);
      if (sample) dump(res_out, res);
    }
    ++m.position_;
    if (sample) {
      m.HcMix(w->hc_head, res, mixed, {});
      m.MatVec(w->output, 0, mixed, logits);
      dump(logit_out, logits);
    }
    if (check) {
      std::vector<float> l2(c.vocab_size);
      if (!step->Step(tokens[pos], l2, other, &error)) Fail(error);
      if (other != res || l2 != logits) Fail("walk differs from Step at " + std::to_string(pos));
    }
    if (pos % stride == stride - 1) { std::printf("%u\n", pos + 1); std::fflush(stdout); }
  }
  if (!res_out || !logit_out) Fail("write");
  std::printf("done%s\n", check ? " (walk equals Step)" : "");
}
