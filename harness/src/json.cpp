#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vjson {

Value Value::boolean(bool v) { Value r; r.type = Type::Bool; r.b = v; return r; }
Value Value::number(double v) { Value r; r.type = Type::Number; r.num = v; return r; }
Value Value::string(std::string v) { Value r; r.type = Type::String; r.str = std::move(v); return r; }
Value Value::array() { Value r; r.type = Type::Array; return r; }
Value Value::object() { Value r; r.type = Type::Object; return r; }

const Value *Value::get(const std::string &key) const {
  if (type != Type::Object) return nullptr;
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

Value *Value::set(const std::string &key, Value v) {
  type = Type::Object;
  obj[key] = std::move(v);
  return &obj[key];
}

double Value::num_or(const std::string &key, double fallback) const {
  const Value *v = get(key);
  return (v && v->type == Type::Number) ? v->num : fallback;
}

std::string Value::str_or(const std::string &key, std::string fallback) const {
  const Value *v = get(key);
  return (v && v->type == Type::String) ? v->str : fallback;
}

bool Value::bool_or(const std::string &key, bool fallback) const {
  const Value *v = get(key);
  return (v && v->type == Type::Bool) ? v->b : fallback;
}

namespace {

struct Parser {
  const std::string &s;
  size_t i = 0;
  std::string err;

  explicit Parser(const std::string &text) : s(text) {}

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }

  bool fail(const std::string &msg) {
    if (err.empty()) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), " at byte %zu", i);
      err = msg + buf;
    }
    return false;
  }

  bool value(Value &out, int depth) {
    if (depth > 64) return fail("nesting too deep");
    ws();
    if (i >= s.size()) return fail("unexpected end of input");
    char c = s[i];
    if (c == '{') return object(out, depth);
    if (c == '[') return array(out, depth);
    if (c == '"') {
      out.type = Value::Type::String;
      return string(out.str);
    }
    if (c == 't') return literal("true", out, Value::boolean(true));
    if (c == 'f') return literal("false", out, Value::boolean(false));
    if (c == 'n') return literal("null", out, Value::null());
    return number(out);
  }

  bool literal(const char *word, Value &out, Value v) {
    size_t n = std::strlen(word);
    if (s.compare(i, n, word) != 0) return fail("bad literal");
    i += n;
    out = std::move(v);
    return true;
  }

  bool number(Value &out) {
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' ||
                            s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
      ++i;
    }
    if (i == start) return fail("expected value");
    std::string tok = s.substr(start, i - start);
    char *end = nullptr;
    double d = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0') return fail("bad number '" + tok + "'");
    out.type = Value::Type::Number;
    out.num = d;
    return true;
  }

  bool string(std::string &out) {
    if (s[i] != '"') return fail("expected string");
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c != '\\') { out.push_back(c); continue; }
      if (i >= s.size()) return fail("bad escape");
      char e = s[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (i + 4 > s.size()) return fail("short \\u escape");
          unsigned code = 0;
          for (int k = 0; k < 4; ++k) {
            char h = s[i++];
            code <<= 4;
            if (h >= '0' && h <= '9') code |= unsigned(h - '0');
            else if (h >= 'a' && h <= 'f') code |= unsigned(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') code |= unsigned(h - 'A' + 10);
            else return fail("bad hex in \\u escape");
          }
          if (code < 0x80) {
            out.push_back(char(code));
          } else if (code < 0x800) {
            out.push_back(char(0xC0 | (code >> 6)));
            out.push_back(char(0x80 | (code & 0x3F)));
          } else {
            out.push_back(char(0xE0 | (code >> 12)));
            out.push_back(char(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(char(0x80 | (code & 0x3F)));
          }
          break;
        }
        default: return fail("unknown escape");
      }
    }
    return fail("unterminated string");
  }

  bool array(Value &out, int depth) {
    ++i;  // '['
    out.type = Value::Type::Array;
    ws();
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (true) {
      Value v;
      if (!value(v, depth + 1)) return false;
      out.arr.push_back(std::move(v));
      ws();
      if (i >= s.size()) return fail("unterminated array");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == ']') { ++i; return true; }
      return fail("expected ',' or ']'");
    }
  }

  bool object(Value &out, int depth) {
    ++i;  // '{'
    out.type = Value::Type::Object;
    ws();
    if (i < s.size() && s[i] == '}') { ++i; return true; }
    while (true) {
      ws();
      std::string key;
      if (i >= s.size() || s[i] != '"') return fail("expected object key");
      if (!string(key)) return false;
      ws();
      if (i >= s.size() || s[i] != ':') return fail("expected ':'");
      ++i;
      Value v;
      if (!value(v, depth + 1)) return false;
      out.obj[key] = std::move(v);
      ws();
      if (i >= s.size()) return fail("unterminated object");
      if (s[i] == ',') { ++i; continue; }
      if (s[i] == '}') { ++i; return true; }
      return fail("expected ',' or '}'");
    }
  }
};

void escape(const std::string &in, std::string &out) {
  out.push_back('"');
  for (unsigned char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(char(c));
        }
    }
  }
  out.push_back('"');
}

void write_number(double d, std::string &out) {
  if (!std::isfinite(d)) { out += "null"; return; }
  char buf[40];
  if (d == std::floor(d) && std::fabs(d) < 1e15) {
    std::snprintf(buf, sizeof(buf), "%.0f", d);
  } else {
    std::snprintf(buf, sizeof(buf), "%.12g", d);
  }
  out += buf;
}

void write(const Value &v, int indent, int depth, std::string &out) {
  const bool pretty = indent >= 0;
  auto newline = [&](int d) {
    if (!pretty) return;
    out.push_back('\n');
    out.append(size_t(d) * size_t(indent), ' ');
  };
  switch (v.type) {
    case Value::Type::Null: out += "null"; break;
    case Value::Type::Bool: out += v.b ? "true" : "false"; break;
    case Value::Type::Number: write_number(v.num, out); break;
    case Value::Type::String: escape(v.str, out); break;
    case Value::Type::Array: {
      if (v.arr.empty()) { out += "[]"; break; }
      out.push_back('[');
      for (size_t k = 0; k < v.arr.size(); ++k) {
        if (k) out.push_back(',');
        newline(depth + 1);
        write(v.arr[k], indent, depth + 1, out);
      }
      newline(depth);
      out.push_back(']');
      break;
    }
    case Value::Type::Object: {
      if (v.obj.empty()) { out += "{}"; break; }
      out.push_back('{');
      bool first = true;
      for (const auto &kv : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        newline(depth + 1);
        escape(kv.first, out);
        out.push_back(':');
        if (pretty) out.push_back(' ');
        write(kv.second, indent, depth + 1, out);
      }
      newline(depth);
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

bool parse(const std::string &text, Value &out, std::string &err) {
  Parser p(text);
  out = Value{};
  if (!p.value(out, 0)) {
    err = p.err;
    return false;
  }
  p.ws();
  if (p.i != text.size()) {
    err = p.err.empty() ? "trailing data after JSON value" : p.err;
    return false;
  }
  return true;
}

std::string dump(const Value &v, int indent) {
  std::string out;
  write(v, indent, 0, out);
  return out;
}

}  // namespace vjson
