#pragma once
#include <map>
#include <string>
#include <vector>

namespace vjson {

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  static Value null() { return Value{}; }
  static Value boolean(bool v);
  static Value number(double v);
  static Value string(std::string v);
  static Value array();
  static Value object();

  bool is_null() const { return type == Type::Null; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  // Object access; returns nullptr when absent or when this is not an object.
  const Value *get(const std::string &key) const;
  Value *set(const std::string &key, Value v);
  // Typed reads with defaults.
  double num_or(const std::string &key, double fallback) const;
  std::string str_or(const std::string &key, std::string fallback) const;
  bool bool_or(const std::string &key, bool fallback) const;
};

// Parse JSON text. On failure returns false and fills err with a position.
bool parse(const std::string &text, Value &out, std::string &err);
// Serialize. indent < 0 emits compact form.
std::string dump(const Value &v, int indent = 2);

}  // namespace vjson
