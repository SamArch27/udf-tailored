#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

// ---------------------------------------------------------------------
// clean_fused_v3.hpp
//
// Unlike clean_fused.hpp, the per-name transform here is deliberately
// left UNFUSED -- it mirrors the literal structure HiPy's compiler
// generates for
//
//     " ".join(sorted([word for word in name.lower().split(' ')
//                       if len(word) > 2]))
//
// i.e. a chain of separate passes (lower -> split -> filter -> sort ->
// join), each materializing its own intermediate list/string, rather
// than clean_fused.hpp's hand-fused single character-scan that lowers,
// splits, and filters all at once. This is intentional: the only
// change relative to the true HiPy-generated baseline should be the
// JSON boundary (below), so that any measured speedup can be
// attributed solely to that, not to also having fused the per-name
// word processing.
//
// Verified against the actual clean_fused_generated.hpp:
//   - try_fn1's val_356 = builtin::json_loads_list_str(val) materializes
//     the raw parsed name list before looping -- that materialization
//     is exactly what this file's streaming parser avoids.
//   - loop_fn4's val_493/val_496 = name.lower() / split(val_493, " ", -1)
//     (maxsplit -1, i.e. unbounded) match str_lower/loop_fn4_split below.
//   - loop_fn5 filters into val_505 by testing each word (val_513)
//     against val_513.size() > 2 -- matches loop_fn5_filter below.
//   - bound_fn6/bound_fn7, the comparators passed to the two
//     std::sort calls, are both just `a < b` -- identical to
//     std::sort's default comparator, so calling plain std::sort with
//     no comparator (as done here) produces the same ordering.
//   - loop_fn6's fold (accumulator string + is_first flag) builds the
//     joined string; the straightforward index-based join loop below
//     produces byte-identical output.
//   - val_422->push_back(val_555) inside loop_fn4 pushes each
//     transformed name directly into the same vector later sorted and
//     passed to json_dumps_list_str -- matches cleaned.push_back(...)
//     in clean_fused() below.
//
// What DOES change relative to clean_fused.hpp is the JSON boundary:
//
//   * Parsing is a hand-written recursive-descent scanner specialized
//     to `list<string>` (replacing nlohmann::json::parse), and it is
//     STREAMED: each decoded name is handed directly to the per-name
//     transform via callback the instant it's decoded. There is no
//     `names` vector of raw parsed strings -- clean_fused.hpp builds
//     that list first and only then loops over it a second time; here
//     the parse loop *is* the transform loop. The only vector that
//     gets materialized is `cleaned` (the transformed names), because
//     it must be fully present before the final sort.
//   * Dumping is a hand-written serializer specialized to
//     `list<string>` (replacing nlohmann::json::dump), writing quoted,
//     escaped output straight into one std::string with no
//     intermediate nlohmann::json value tree.
//   * Both sorts (per-name words, and the outer name list) are plain
//     std::sort -- no insertion sort. (clean_fused_v2.hpp's
//     `insertion_sort_strings` was actually just a std::sort call
//     under a misleading name, so that wasn't the source of v2's
//     slowdown. The much more likely culprit: v2 took `val` *by
//     value*, i.e. `clean_fused(std::string val)`, which copies the
//     entire input string on every call before doing anything else.
//     This version takes `const std::string &val` to avoid that copy.)
//
// Exception semantics are identical to clean_fused.hpp: malformed
// JSON, a non-array top-level value, or any array element that isn't a
// JSON string all fall through to returning "[]".
// ---------------------------------------------------------------------

namespace clean_detail {

// Signals "fall through to the except path" -- mirrors the original
// Python's bare `except:`. We don't distinguish *why* validation
// failed, only that it did.
struct CleanParseError : std::exception {
  const char *what() const noexcept override { return "clean: malformed input"; }
};

// ---- specialized streaming JSON parser for `["str", "str", ...]` ------
//
// Calls on_name(std::string&&) the moment each string is decoded, so
// the caller can transform-and-discard each name immediately instead
// of holding a full parsed list in memory.
template <typename OnName>
inline void parse_string_array(const std::string &s, OnName &&on_name) {
  const char *p = s.data();
  const char *end = p + s.size();

  auto skip_ws = [&]() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  };
  auto expect = [&](char c) {
    if (p >= end || *p != c) throw CleanParseError();
    ++p;
  };

  // Decodes one JSON string literal starting at '"'. FAST PATH: scans
  // ahead for the closing '"' first; if no backslash escape or raw
  // control char appears before it (the common case for ordinary
  // names), the whole payload is built with the (ptr, len) constructor
  // in one shot -- this lets std::string's small-string buffer (~15
  // bytes on libstdc++) hold short names for free, and gives longer
  // ones exactly one right-sized allocation. This matters a lot: the
  // previous version called `out.reserve(16)` unconditionally before
  // decoding, which -- because 16 exceeds the small-string capacity --
  // forced a heap allocation for *every* name regardless of its actual
  // length, even ones that would otherwise fit in the small-string
  // buffer for free. That was almost certainly the dominant cost of
  // parse_string_array. SLOW PATH (escape present): copy the
  // escape-free prefix in one shot the same way, then continue
  // char-by-char decoding only from the escape onward.
  auto parse_json_string = [&]() -> std::string {
    expect('"');
    const char *scan = p;
    while (scan < end) {
      unsigned char c = (unsigned char) *scan;
      if (c == '"') {
        std::string out(p, static_cast<size_t>(scan - p));
        p = scan + 1;
        return out;
      }
      if (c == '\\' || c < 0x20) break;
      ++scan;
    }
    if (scan >= end) throw CleanParseError();  // unterminated string

    std::string out(p, static_cast<size_t>(scan - p));  // escape-free prefix, one shot
    p = scan;
    while (true) {
      if (p >= end) throw CleanParseError();
      char c = *p;
      if (c == '"') {
        ++p;
        return out;
      }
      if (static_cast<unsigned char>(c) < 0x20) throw CleanParseError();  // bare control char: illegal
      if (c == '\\') {
        ++p;
        if (p >= end) throw CleanParseError();
        char esc = *p;
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (end - p < 5) throw CleanParseError();
            auto hex_val = [&](char h) -> int {
              if (h >= '0' && h <= '9') return h - '0';
              if (h >= 'a' && h <= 'f') return h - 'a' + 10;
              if (h >= 'A' && h <= 'F') return h - 'A' + 10;
              throw CleanParseError();
            };
            uint32_t cp = 0;
            for (int i = 0; i < 4; ++i) cp = (cp << 4) | hex_val(p[1 + i]);
            p += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF) {  // high surrogate: expect \uDCxx low half
              if (end - p < 7 || p[1] != '\\' || p[2] != 'u') throw CleanParseError();
              uint32_t lo = 0;
              for (int i = 0; i < 4; ++i) lo = (lo << 4) | hex_val(p[3 + i]);
              if (lo < 0xDC00 || lo > 0xDFFF) throw CleanParseError();
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              p += 6;
            }
            if (cp <= 0x7F) {
              out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FF) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default:
            throw CleanParseError();
        }
        ++p;
      } else {
        out.push_back(c);
        ++p;
      }
    }
  };

  skip_ws();
  expect('[');
  skip_ws();
  if (p < end && *p == ']') {
    ++p;
  } else {
    while (true) {
      skip_ws();
      if (p >= end || *p != '"') {
        // Any element that isn't a JSON string -- number, nested array,
        // object, bool, null -- mirrors the AttributeError Python would
        // raise calling .lower() on a non-string element.
        throw CleanParseError();
      }
      on_name(parse_json_string());
      skip_ws();
      if (p >= end) throw CleanParseError();
      if (*p == ',') {
        ++p;
        continue;
      }
      if (*p == ']') {
        ++p;
        break;
      }
      throw CleanParseError();
    }
  }
  skip_ws();
  if (p != end) throw CleanParseError();  // trailing garbage after the array
}

// ---- specialized JSON serializer for list<string> ----------------------
//
// Iterates the (already-sorted) result vector directly, writing quoted,
// escaped output straight into a single std::string -- no intermediate
// generic JSON value tree.
inline std::string dump_string_array(const std::vector<std::string> &v) {
  std::string out;
  size_t reserve_len = 2;  // '[' + ']'
  for (const auto &s : v) reserve_len += s.size() + 3;  // quotes + comma, worst case
  out.reserve(reserve_len);

  out.push_back('[');
  bool first = true;
  for (const auto &s : v) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    for (char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (static_cast<unsigned char>(c) < 0x20) {
            char buf[7];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
            out += buf;
          } else {
            out.push_back(c);
          }
      }
    }
    out.push_back('"');
  }
  out.push_back(']');
  return out;
}

// ---- name.lower() -------------------------------------------------------
//
// A standalone pass over the whole name, matching the generated code's
// `name.lower()` call as its own step (not folded into the split scan).
inline std::string str_lower(const std::string &s) {
  std::string out;
  out.resize(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    out[i] = (char) std::tolower((unsigned char) s[i]);
  }
  return out;
}

// ---- loop_fn4: name.split(' ') -------------------------------------------
//
// Builds the FULL split result -- every word, including 0/1/2-length
// ones -- exactly like the generated code's `val_496 =
// builtin::string::split(val_493, " ", -1)` does, before any filtering
// happens (maxsplit = -1, i.e. unbounded, confirmed against the actual
// clean_fused_generated.hpp). Matches Python's `str.split(' ')`
// semantics precisely: splitting on the literal ' ' separator does NOT
// collapse consecutive spaces, so "a  b".split(' ') == ["a", "", "b"],
// and a leading/trailing space produces a leading/trailing "" element.
// (Those empty elements never survive the len > 2 filter in loop_fn5,
// but this function itself makes no such assumption -- it's a faithful,
// unfiltered split.)
inline std::vector<std::string> loop_fn4_split(const std::string &lowered) {
  std::vector<std::string> val_496;
  size_t start = 0;
  for (size_t i = 0; i <= lowered.size(); ++i) {
    if (i == lowered.size() || lowered[i] == ' ') {
      val_496.emplace_back(lowered, start, i - start);
      start = i + 1;
    }
  }
  return val_496;
}

// ---- loop_fn5: [word for word in val_496 if len(word) > 2] ---------------
//
// A second, separate pass over the full split result, matching the
// generated code's loop_fn5 exactly: val_513 there is the *current
// word* being tested (`int64_t val_515 = val_513.size(); ... if
// (val_515 > 2) val_514->push_back(val_513);`), and val_514/val_505 is
// the filtered accumulator vector -- confirmed against the actual
// clean_fused_generated.hpp.
inline std::vector<std::string> loop_fn5_filter(const std::vector<std::string> &val_496) {
  std::vector<std::string> val_505;
  val_505.reserve(val_496.size());
  for (const auto &val_513 : val_496) {
    if (val_513.size() > 2) val_505.push_back(val_513);
  }
  return val_505;
}

// ---- per-name transform: name.lower().split(' ') -> filter -> sorted -> join
//
// Chains the steps above exactly as the Python source (and HiPy's
// generated code) does: each stage consumes and produces a whole
// list/string, rather than clean_fused.hpp's single fused scan.
inline std::string transform_name(const std::string &name) {
  std::string lowered = str_lower(name);
  std::vector<std::string> val_496 = loop_fn4_split(lowered);
  std::vector<std::string> words = loop_fn5_filter(val_496);

  std::sort(words.begin(), words.end());

  std::string joined;
  size_t joined_len = 0;
  for (const auto &w : words) joined_len += w.size();
  if (!words.empty()) joined_len += words.size() - 1;
  joined.reserve(joined_len);
  for (size_t i = 0; i < words.size(); i++) {
    if (i) joined.push_back(' ');
    joined += words[i];
  }
  return joined;
}

}  // namespace clean_detail

inline std::string clean_manual(const std::string &val) {
  try {
    std::vector<std::string> cleaned;
    // Streamed: each parsed name is transformed immediately in the
    // parser's callback. The raw name never exists as a standalone
    // vector element -- only the transform's *output* is pushed here,
    // so we never materialize the intermediate `[name.lower() for ...]`-
    // equivalent list at all.
    clean_detail::parse_string_array(val, [&](std::string &&name) {
      cleaned.push_back(clean_detail::transform_name(name));
    });

    std::sort(cleaned.begin(), cleaned.end());
    return clean_detail::dump_string_array(cleaned);
  } catch (...) {
    return std::string("[]", 2);
  }
}