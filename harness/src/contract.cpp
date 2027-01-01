#include "contract.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#include "sha256.h"

namespace vharness {
namespace {

bool read_file(const std::string &path, std::string &out, std::string &err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool dims_from_json(const vjson::Value &v, std::vector<int> &out,
                    std::string &err) {
  if (!v.is_array()) {
    err = "shape must be an array of ints";
    return false;
  }
  out.clear();
  for (const auto &d : v.arr) {
    if (!d.is_number() || d.num < 1 || d.num > 1e9) {
      err = "shape dimension must be a positive integer";
      return false;
    }
    out.push_back(int(d.num));
  }
  return true;
}

}  // namespace

bool is_device_backend(const std::string &backend) {
  return backend == "metal" || backend == "rocm";
}

bool op_supported(const std::string &op) {
  return op == "transpose" || op == "exp" || op == "rmsnorm" || op == "gemm";
}

bool op_out_elems(const std::string &op, const std::vector<int> &dims,
                  size_t &n, std::string &err) {
  if (op == "transpose") {
    if (dims.size() != 2) { err = "transpose takes [M, N]"; return false; }
    n = size_t(dims[0]) * size_t(dims[1]);
    return true;
  }
  if (op == "exp") {
    if (dims.size() != 1) { err = "exp takes [N]"; return false; }
    n = size_t(dims[0]);
    return true;
  }
  if (op == "rmsnorm") {
    if (dims.size() != 1) { err = "rmsnorm takes [N]"; return false; }
    n = size_t(dims[0]);
    return true;
  }
  if (op == "gemm") {
    if (dims.size() != 3) { err = "gemm takes [M, N, K]"; return false; }
    n = size_t(dims[0]) * size_t(dims[1]);
    return true;
  }
  err = "unsupported op '" + op + "'";
  return false;
}

std::string shape_str(const std::vector<int> &dims) {
  std::string s = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(dims[i]);
  }
  return s + "]";
}

int reduction_depth(const Contract &c, const std::vector<int> &dims) {
  if (c.op == "gemm" && dims.size() == 3) return dims[2];
  if (c.op == "rmsnorm" && dims.size() == 1) return dims[0];
  if (c.op == "transpose" && dims.size() == 2) return 1;
  if (c.op == "exp" && dims.size() == 1) return 1;
  return 1;
}

double unit_roundoff(const std::string &precision) {
  if (precision == "fp16") return 1.0 / 2048.0;      // 2^-11
  if (precision == "bf16") return 1.0 / 256.0;       // 2^-8
  if (precision == "fp8") return 1.0 / 16.0;         // 2^-4 (E4M3)
  return 1.0 / 16777216.0;                           // 2^-24 fp32
}

std::string canonical_json(const vjson::Value &v) { return vjson::dump(v, -1); }

bool validate_contract(const Contract &c, std::string &err) {
  if (c.schema != 1) { err = "unsupported contract schema"; return false; }
  if (c.kernel.empty()) { err = "contract missing kernel"; return false; }
  if (!op_supported(c.op)) {
    err = "unsupported op '" + c.op + "'";
    return false;
  }
  if (c.entry.empty()) { err = "contract missing entry"; return false; }
  if (c.cls != "bitwise_exact" && c.cls != "ulp" && c.cls != "reduction") {
    err = "unknown tolerance class '" + c.cls + "'";
    return false;
  }
  if (c.tuning_shapes.empty()) { err = "contract has no tuning shapes"; return false; }
  for (const auto &s : c.tuning_shapes) {
    size_t n = 0;
    std::string e;
    if (!op_out_elems(c.op, s, n, e)) { err = "shape " + shape_str(s) + ": " + e; return false; }
    if (s.size() != (c.op == "gemm" ? 3u : (c.op == "transpose" ? 2u : 1u))) {
      err = "shape " + shape_str(s) + " has wrong rank for op " + c.op;
      return false;
    }
  }
  if (c.compile_flags.empty()) { err = "contract has no compile flags"; return false; }
  for (const auto &f : c.compile_flags) {
    for (const auto &bad : c.forbid_flags) {
      if (f == bad) {
        err = "contract compile flags contain forbidden flag '" + bad + "'";
        return false;
      }
    }
  }
  return true;
}

bool load_contract(const std::string &path, Contract &c, std::string &err) {
  std::string text;
  if (!read_file(path, text, err)) return false;
  vjson::Value v;
  std::string perr;
  if (!vjson::parse(text, v, perr)) {
    err = path + ": invalid JSON: " + perr;
    return false;
  }
  if (!v.is_object()) { err = path + ": contract must be a JSON object"; return false; }

  c = Contract{};
  c.path = path;
  c.raw = v;
  c.hash = vhash::sha256_hex(canonical_json(v));
  c.schema = int(v.num_or("schema", 1));
  c.kernel = v.str_or("kernel", "");
  c.backend = v.str_or("backend", "cpu-plugin");
  c.op = v.str_or("op", "");
  c.entry = v.str_or("entry", "");
  c.cls = v.str_or("class", "reduction_gemm");
  if (c.cls == "reduction_gemm" || c.cls == "reduction_softmax") c.cls = "reduction";
  c.accum_precision = v.str_or("accum_precision", "fp32");
  c.subnormal_policy = v.str_or("subnormal_policy", "strict");
  c.eps = v.num_or("eps", 1e-6);
  c.ulp_max = v.num_or("ulp_max", 1.0);
  c.transcendental_ulp_max = v.num_or("transcendental_ulp_max", 4.0);
  c.allow_nondeterminism = v.bool_or("allow_nondeterminism", false);

  if (const vjson::Value *cf = v.get("compile")) {
    if (const vjson::Value *flags = cf->get("flags")) {
      for (const auto &f : flags->arr) c.compile_flags.push_back(f.str);
    }
    if (const vjson::Value *flags = cf->get("forbid")) {
      for (const auto &f : flags->arr) c.forbid_flags.push_back(f.str);
    }
    c.fast_math = cf->bool_or("fast_math", false);
  }
  if (const vjson::Value *launch = v.get("launch")) {
    c.threads_per_group = int(launch->num_or("threads_per_group", c.threads_per_group));
    c.elements_per_thread =
        int(launch->num_or("elements_per_thread", c.elements_per_thread));
    c.arch = launch->str_or("arch", c.arch);
  }
  if (c.compile_flags.empty()) c.compile_flags.push_back("-O3");
  if (c.forbid_flags.empty()) {
    c.forbid_flags = {"-ffast-math", "-funsafe-math-optimizations", "-Ofast",
                      "-ffinite-math-only", "-fno-trapping-math"};
  }

  if (const vjson::Value *b = v.get("budgets")) {
    c.spill_bytes_max = b->num_or("spill_bytes_max", c.spill_bytes_max);
    c.lds_bytes_max = b->num_or("lds_bytes_max", c.lds_bytes_max);
    c.occupancy_min_pct = b->num_or("occupancy_min_pct", c.occupancy_min_pct);
    c.compute_bound_exception = b->bool_or("compute_bound_exception", false);
  }
  if (const vjson::Value *cb = v.get("cache_bust")) {
    c.cache_min_bytes = (long long)cb->num_or("min_bytes", (double)c.cache_min_bytes);
  }
  if (const vjson::Value *sh = v.get("shapes")) {
    if (const vjson::Value *tune = sh->get("tuning")) {
      for (const auto &s : tune->arr) {
        std::vector<int> dims;
        std::string e;
        if (!dims_from_json(s, dims, e)) { err = "tuning " + e; return false; }
        c.tuning_shapes.push_back(dims);
      }
    }
  }
  // Knob spaces stay in the raw contract; the deterministic tuner reads them.
  return true;
}

bool load_sealed(const std::string &path, Sealed &s, std::string &err) {
  std::string text;
  if (!read_file(path, text, err)) return false;
  vjson::Value v;
  std::string perr;
  if (!vjson::parse(text, v, perr)) {
    err = path + ": invalid JSON: " + perr;
    return false;
  }
  if (!v.is_object()) { err = path + ": sealed contract must be an object"; return false; }
  s = Sealed{};
  s.path = path;
  s.raw = v;
  s.hash = vhash::sha256_hex(canonical_json(v));
  s.jitter_shapes = v.bool_or("jitter_shapes", true);
  if (const vjson::Value *shapes = v.get("holdout")) {
    for (const auto &sh : shapes->arr) {
      std::vector<int> dims;
      std::string e;
      if (!dims_from_json(sh, dims, e)) { err = "holdout " + e; return false; }
      s.holdout_shapes.push_back(dims);
    }
  }
  if (const vjson::Value *keys = v.get("keys")) {
    s.verify_key = keys->str_or("verify_key", "");
  }
  if (s.verify_key.empty()) {
    err = path + ": sealed contract missing keys.verify_key";
    return false;
  }
  return true;
}

}  // namespace vharness
