#ifndef BUILTIN_H
#define BUILTIN_H
#include "simdjson.h"
#include "builtin_commons.h"
#include "builtin_date.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <fstream>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <random>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <optional>
#include <charconv>
#include <cmath>
#include <cstdlib>

#include "datastructures.h"

namespace {
    // taken from
    // https://stackoverflow.com/questions/1798112/removing-leading-and-trailing-spaces-from-a-string
    inline std::string_view ltrim(std::string_view str) {
        const auto pos(str.find_first_not_of(" \t\n\r\f\v"));
        str.remove_prefix(std::min(pos, str.length()));
        return str;
    }

    inline std::string_view rtrim(std::string_view str) {
        const auto pos(str.find_last_not_of(" \t\n\r\f\v"));
        str.remove_suffix(std::min(str.length() - pos - 1, str.length()));
        return str;
    }

    inline std::string_view trim(std::string_view str) {
        str = ltrim(str);
        str = rtrim(str);
        return str;
    }
}

namespace builtin {
    void print(std::string arg) {
        std::cout << arg << std::endl;
    }

    // Formats a float the way CPython's repr()/str() does: the shortest
    // decimal digit string that round-trips back to the same double,
    // rendered in fixed notation when the decimal point falls in [-3, 16]
    // (Python's own threshold -- see format_float_short in
    // Python/pystrtod.c) and in scientific notation ("d.ddde+XX", exponent
    // always signed and at least 2 digits) otherwise. This replaces an
    // earlier version that always printed a fixed 6 decimal places, which
    // silently truncated precision (e.g. 10.0/1.09 printed as "9.174312"
    // instead of Python's "9.174311926605505").
    template<class X>
    inline std::string float_to_string(X arg) {
        double val = static_cast<double>(arg);
        if (std::isnan(val)) {
            return "nan";
        }
        if (std::isinf(val)) {
            return val < 0 ? "-inf" : "inf";
        }
        bool negative = std::signbit(val);
        double mag = negative ? -val : val;
        if (mag == 0.0) {
            return negative ? "-0.0" : "0.0";
        }

        char buf[64];
        auto conv = std::to_chars(buf, buf + sizeof(buf), mag, std::chars_format::scientific);
        std::string sci(buf, conv.ptr);

        size_t epos = sci.find('e');
        std::string mantissa = sci.substr(0, epos);
        int exp = std::atoi(sci.c_str() + epos + 1);

        std::string digits;
        digits.reserve(mantissa.size());
        for (char c : mantissa) {
            if (c != '.') {
                digits.push_back(c);
            }
        }
        int n = static_cast<int>(digits.size());
        // value == 0.<digits> * 10^decpt
        int decpt = exp + 1;

        std::string result;
        bool use_exp = (decpt <= -4) || (decpt > 16);
        if (!use_exp) {
            if (decpt <= 0) {
                result = "0.";
                result.append(static_cast<size_t>(-decpt), '0');
                result += digits;
            } else if (decpt >= n) {
                result = digits;
                result.append(static_cast<size_t>(decpt - n), '0');
                result += ".0";
            } else {
                result = digits.substr(0, decpt) + "." + digits.substr(decpt);
            }
        } else {
            result = digits.substr(0, 1);
            if (n > 1) {
                result += "." + digits.substr(1);
            }
            int e = decpt - 1;
            result += "e";
            result += (e >= 0 ? "+" : "-");
            std::string estr = std::to_string(std::abs(e));
            if (estr.size() < 2) {
                estr = "0" + estr;
            }
            result += estr;
        }
        if (negative) {
            result = "-" + result;
        }
        return result;
    }

    // A single process-wide (thread_local, so still safe under threading)
    // RNG, matching how random.gauss() is normally used: seeded once,
    // reused across many calls, not reseeded per call.
    inline thread_local std::mt19937_64 hipy_rng{std::random_device{}()};

    inline double random_gauss(double mu, double sigma) {
        std::normal_distribution<double> dist(mu, sigma);
        return dist(hipy_rng);
    }

    // Fills `result` (assumed empty) in place -- shared by the
    // heap-allocating json_loads_list_str below and cppbackend's
    // boxed=False codegen path, same rationale as string::split_into
    // above.
    //
    // Uses simdjson's DOM API (simdjson::dom::parser/element), not its
    // on-demand API: unlike on-demand's forward-only iterators, a DOM
    // element is a freely re-examinable handle into an already-fully-
    // materialized tape/tree -- parser.parse(s) eagerly parses and
    // unescapes the whole document up front, the same way
    // nlohmann::json::parse(s) (what this replaces) did, and .parse()
    // takes a std::string directly with no separate padded_string step
    // needed (unlike on-demand's parser::iterate). That eager-parse cost
    // is paid regardless of API choice for these functions -- each of
    // them only ever needs a single fixed shape, walked once, so DOM's
    // up-front tree-building buys back a real win: array/object know
    // their own size() in O(1) (a tape lookup) rather than needing a
    // full scan, letting the std::vector `.reserve()` below actually
    // happen for the first time since the nlohmann version.
    //
    // Every simdjson call below goes through its error-code style (a
    // `simdjson_result<T>`'s two-argument `.get(out)`, checked as a
    // bool) rather than its exception-throwing style (assigning/
    // converting a `simdjson_result<T>` directly, which throws
    // simdjson::simdjson_error on failure). Both styles coexist in the
    // same simdjson build; this file deliberately never lets a bare
    // simdjson::simdjson_error cross one of these functions' boundary --
    // HipyError is the only exception type any HiPy runtime function
    // throws, so every simdjson failure (malformed input, or input
    // that's valid JSON but the wrong shape) is turned into one
    // explicitly, at the point it's detected, rather than caught after
    // the fact from a try/catch around the whole function.
    // Non-throwing "_try_into" loaders: each returns nullptr on success, or
    // a static error message on failure (malformed JSON / wrong shape) --
    // no exception is ever constructed or thrown. A throw/catch costs
    // ~3 us vs ~60 ns for simdjson itself to reject an input, and
    // generated code inside a try/except body hits that failure path on
    // every non-JSON row (see CPPBackend._in_try_fn). The plain "_into"
    // functions wrap these and throw HipyError, for use outside a try body.
    inline const char* json_loads_list_str_try_into(std::vector<std::string>& result, const std::string& s) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(s).get(doc)) {
            return "json.loads: malformed JSON";
        }
        simdjson::dom::array arr;
        if (doc.get_array().get(arr)) {
            return "json.loads: expected a JSON array, got a different JSON type";
        }
        result.reserve(arr.size());
        for (auto element : arr) {
            std::string_view sv;
            if (element.get_string().get(sv)) {
                return "json.loads: expected every array element to be a JSON string";
            }
            result.emplace_back(sv);
        }
        return nullptr;
    }

    // Throwing form of json_loads_list_str_try_into above: for use outside a try/except
    // body, where a failure has to surface as an exception.
    inline void json_loads_list_str_into(std::vector<std::string>& result, const std::string& s) {
        if (const char* err = json_loads_list_str_try_into(result, s)) {
            throw HipyError(err);
        }
    }

    inline builtin::ref_ptr<std::vector<std::string>> json_loads_list_str(const std::string& s) {
        auto result = builtin::make_ref<std::vector<std::string>>();
        json_loads_list_str_into(*result, s);
        return result;
    }

    // JSON-quotes/escapes a single string the way Python's json.dumps
    // does with its defaults (ensure_ascii=False, i.e. the encoder HiPy's
    // nlohmann-based version already matched): '"' and '\\' backslash-
    // escaped, the six named short escapes for \b \f \n \r \t, every other
    // C0 control character (U+0000-U+001F) as a lowercase-hex \u00XX
    // escape, and every other byte -- including raw multi-byte UTF-8
    // sequences -- passed through unescaped. simdjson has no equivalent to
    // nlohmann::json(s).dump() (it's a parser, not a serializer), so this
    // replaces it directly; shared by json_dumps_str_escape and
    // json_dumps_list_str below so the two can't drift apart.
    inline void json_escape_string_into(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        static const char hexdigits[] = "0123456789abcdef";
                        out += "\\u00";
                        out.push_back(hexdigits[(c >> 4) & 0xF]);
                        out.push_back(hexdigits[c & 0xF]);
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    // One-element counterpart to json_dumps_list_str below: JSON-quote/
    // escape a single string. hipy/lib/json.py's dumps() is written as a
    // plain traced for loop that calls this once per list element rather
    // than calling json_dumps_list_str on the whole list, specifically so
    // that when its input is itself a comprehension/genexp result, HiPy's
    // generic loop-fusion pass (hipy/opt/list_patterns.py) can fuse the
    // two loops and skip materializing the intermediate list -- this
    // leaf is the only genuinely new C++ that took, everything else is
    // the existing str.join-shaped accumulation loop.
    inline std::string json_dumps_str_escape(const std::string& s) {
        std::string result;
        json_escape_string_into(result, s);
        return result;
    }

    // Specialized json.dumps: takes list[str] and serializes it to a JSON
    // array string, with standard JSON string escaping (quotes, backslashes,
    // control characters, etc.) handled by json_escape_string_into for each
    // element.
    //
    // Python's json.dumps default separators are (", ", ": ") -- i.e. a
    // space after every comma (and colon, for objects) even without
    // indent=. To match CPython's actual output byte-for-byte, this joins
    // the per-element escaped strings with ", " by hand rather than
    // producing a fully compact array.
    inline std::string json_dumps_list_str(const builtin::ref_ptr<std::vector<std::string>>& list) {
        std::string result = "[";
        bool first = true;
        for (const auto& s : *list) {
            if (!first) {
                result += ", ";
            }
            first = false;
            json_escape_string_into(result, s);
        }
        result += "]";
        return result;
    }

    // Specialized json.loads: like json_loads_list_str above, but for a
    // flat JSON *object* whose values are all strings -- e.g.
    // {"a": "b", "c": "d"} -- rather than an array. Same rationale: a
    // static dict[str,str] type is all HiPy can give this without a much
    // larger variant/union-typing effort, so this rejects (sets an error)
    // anything that isn't shaped that way, same as the list[str] version.
    // Fills `result` (assumed empty) in place -- see
    // json_loads_list_str_into above for the rationale.
    inline const char* json_loads_dict_str_str_try_into(builtin::string_keyed_map<std::string>& result, const std::string& s) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(s).get(doc)) {
            return "json.loads: malformed JSON";
        }
        simdjson::dom::object obj;
        if (doc.get_object().get(obj)) {
            return "json.loads: expected a JSON object, got a different JSON type";
        }
        for (auto [key, value] : obj) {
            std::string_view sv;
            if (value.get_string().get(sv)) {
                return "json.loads: expected every object value to be a JSON string";
            }
            result[std::string(key)] = std::string(sv);
        }
        return nullptr;
    }

    // Throwing form of json_loads_dict_str_str_try_into above: for use outside a try/except
    // body, where a failure has to surface as an exception.
    inline void json_loads_dict_str_str_into(builtin::string_keyed_map<std::string>& result, const std::string& s) {
        if (const char* err = json_loads_dict_str_str_try_into(result, s)) {
            throw HipyError(err);
        }
    }

    inline builtin::ref_ptr<builtin::string_keyed_map<std::string>> json_loads_dict_str_str(const std::string& s) {
        auto result = builtin::make_ref<builtin::string_keyed_map<std::string>>();
        json_loads_dict_str_str_into(*result, s);
        return result;
    }

    // Specialized json.loads: a JSON *array of objects*, each object's
    // values all strings -- e.g. [{"a": "b"}, {"c": "d"}] -- i.e.
    // list[dict[str,str]]. Companion to json_loads_list_str and
    // json_loads_dict_str_str above (same rationale: a static type is
    // all HiPy can give this without a much larger variant/union-typing
    // effort), added for jsonparse's `isinstance(data, list)` branch,
    // where each list element is itself treated as a dict.
    // Fills `result` in place -- see json_loads_list_str_into above for
    // the rationale. Only the outer vector gets a boxed=False path here:
    // each element is still an independently-allocated
    // ref_ptr<string_keyed_map<std::string>>, since unboxing a *nested*
    // container would need escape analysis to reason about an inner
    // value's lifetime relative to elements of an outer container it
    // doesn't own the storage of -- a materially different (and
    // currently unimplemented) analysis from the single-level case this
    // function's caller handles. The outer vector's own storage -- one
    // heap allocation and refcount instead of two per call -- is still
    // real savings whenever the list itself never escapes (e.g. it's
    // only iterated), which is the common case.
    inline const char* json_loads_list_dict_str_str_try_into(std::vector<builtin::ref_ptr<builtin::string_keyed_map<std::string>>>& result, const std::string& s) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(s).get(doc)) {
            return "json.loads: malformed JSON";
        }
        simdjson::dom::array arr;
        if (doc.get_array().get(arr)) {
            return "json.loads: expected a JSON array, got a different JSON type";
        }
        result.reserve(arr.size());
        for (auto element : arr) {
            simdjson::dom::object obj;
            if (element.get_object().get(obj)) {
                return "json.loads: expected every array element to be a JSON object";
            }
            auto out = builtin::make_ref<builtin::string_keyed_map<std::string>>();
            for (auto [key, value] : obj) {
                std::string_view sv;
                if (value.get_string().get(sv)) {
                    return "json.loads: expected every object value to be a JSON string";
                }
                (*out)[std::string(key)] = std::string(sv);
            }
            result.push_back(out);
        }
        return nullptr;
    }

    // Throwing form of json_loads_list_dict_str_str_try_into above: for use outside a try/except
    // body, where a failure has to surface as an exception.
    inline void json_loads_list_dict_str_str_into(std::vector<builtin::ref_ptr<builtin::string_keyed_map<std::string>>>& result, const std::string& s) {
        if (const char* err = json_loads_list_dict_str_str_try_into(result, s)) {
            throw HipyError(err);
        }
    }

    inline builtin::ref_ptr<std::vector<builtin::ref_ptr<builtin::string_keyed_map<std::string>>>>
    json_loads_list_dict_str_str(const std::string& s) {
        auto result = builtin::make_ref<std::vector<builtin::ref_ptr<builtin::string_keyed_map<std::string>>>>();
        json_loads_list_dict_str_str_into(*result, s);
        return result;
    }

    // Specialized json.loads: a JSON array of arrays, each inner array's
    // elements all strings -- e.g. [["a","1"],["b","2"]] -- i.e.
    // list[list[str]]. Companion to json_loads_list_str above (same
    // rationale), added for jaccard's `type(x) == list` branch, where
    // each outer-array element is itself treated as a nested list.
    // Fills `result` in place -- see json_loads_list_dict_str_str_into
    // above for why only the outer vector gets a boxed=False path (the
    // inner per-element vectors stay ref_ptr).
    inline const char* json_loads_list_list_str_try_into(std::vector<builtin::ref_ptr<std::vector<std::string>>>& result, const std::string& s) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(s).get(doc)) {
            return "json.loads: malformed JSON";
        }
        simdjson::dom::array arr;
        if (doc.get_array().get(arr)) {
            return "json.loads: expected a JSON array, got a different JSON type";
        }
        result.reserve(arr.size());
        for (auto element : arr) {
            simdjson::dom::array inner_arr;
            if (element.get_array().get(inner_arr)) {
                return "json.loads: expected every array element to be a JSON array";
            }
            auto inner = builtin::make_ref<std::vector<std::string>>();
            inner->reserve(inner_arr.size());
            for (auto item : inner_arr) {
                std::string_view sv;
                if (item.get_string().get(sv)) {
                    return "json.loads: expected every inner array element to be a JSON string";
                }
                inner->emplace_back(sv);
            }
            result.push_back(inner);
        }
        return nullptr;
    }

    // Throwing form of json_loads_list_list_str_try_into above: for use outside a try/except
    // body, where a failure has to surface as an exception.
    inline void json_loads_list_list_str_into(std::vector<builtin::ref_ptr<std::vector<std::string>>>& result, const std::string& s) {
        if (const char* err = json_loads_list_list_str_try_into(result, s)) {
            throw HipyError(err);
        }
    }

    inline builtin::ref_ptr<std::vector<builtin::ref_ptr<std::vector<std::string>>>>
    json_loads_list_list_str(const std::string& s) {
        auto result = builtin::make_ref<std::vector<builtin::ref_ptr<std::vector<std::string>>>>();
        json_loads_list_list_str_into(*result, s);
        return result;
    }

    // Note: a previous version of this file had json_is_*/json_classify
    // functions here backing hipy/speculative.py's compile_speculative
    // dispatcher, hand-written for a fixed menu of 4 shapes. That
    // dispatcher now generates its own classify/convert C++ functions on
    // demand for whatever shapes a UDF actually specializes on (any shape
    // expressible in hipy/json_shapes.py's grammar, not just these 4) --
    // see hipy/cppbackend/__init__.py's _ensure_json_shape_helpers and the
    // "json.loads_shape"/"json.classify_shapes" builtin codegen cases --
    // so nothing here needs a fixed, hand-written classify helper anymore.

    namespace string {
        inline std::string strip(std::string_view arg) {
            return std::string(trim(arg));
        }
        inline std::string rstrip(std::string_view arg) {
            return std::string(rtrim(arg));
        }


        // Fills `result` (assumed empty) in place -- the actual split
        // logic, shared by the heap-allocating `split` below (for a
        // value that escapes its creating function, so needs the usual
        // ref_ptr) and cppbackend's boxed=False codegen path (for a
        // value hipy/opt/escape_analysis.py has proven never escapes,
        // which instead declares a plain stack std::vector at the call
        // site and fills it directly via this same helper -- see
        // generate_builtin's "scalar.string.split" case).
        inline void split_into(std::vector<std::string>& result, const std::string& s, const std::string& pattern, int64_t maxsplit) {
            size_t pos = 0;
            while (pos != std::string::npos) {
                if(result.size()==maxsplit) {
                    result.push_back(s.substr(pos));
                    break;
                }
                auto foundPos = s.find(pattern, pos);
                if (foundPos == std::string::npos) {
                    result.push_back(s.substr(pos));
                    break;
                }
                result.push_back(s.substr(pos, foundPos - pos));
                pos = foundPos + pattern.size();
            }
        }

        inline builtin::ref_ptr<std::vector<std::string>> split(const std::string& s, const std::string& pattern,int64_t maxsplit) {
            std::vector<std::string> result;
            split_into(result, s, pattern, maxsplit);
            return builtin::make_ref<std::vector<std::string>>(std::move(result));
        }

        // Fills `result` in place -- see split_into above for why this
        // split exists separately from split_whitespace below.
        inline void split_whitespace_into(std::vector<std::string>& result, const std::string& s, int64_t maxsplit) {
            size_t pos = 0;
            size_t n = s.size();
            auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
            while (pos < n) {
                while (pos < n && is_space(s[pos])) pos++;
                if (pos >= n) break;
                if (maxsplit >= 0 && (int64_t) result.size() >= maxsplit) {
                    result.push_back(s.substr(pos));
                    break;
                }
                size_t start = pos;
                while (pos < n && !is_space(s[pos])) pos++;
                result.push_back(s.substr(start, pos - start));
            }
        }

        // Mirrors Python's str.split() with no separator: split on runs of
        // whitespace, discarding leading/trailing whitespace and producing
        // no empty tokens (unlike split(' ', ...), which does).
        inline builtin::ref_ptr<std::vector<std::string>> split_whitespace(const std::string& s, int64_t maxsplit) {
            std::vector<std::string> result;
            split_whitespace_into(result, s, maxsplit);
            return builtin::make_ref<std::vector<std::string>>(std::move(result));
        }

        // Mirrors Python's str.count(sub): number of non-overlapping
        // occurrences.
        inline int64_t count(std::string_view s, const std::string& sub) {
            if (sub.empty()) {
                return (int64_t) s.size() + 1;
            }
            int64_t n = 0;
            size_t pos = 0;
            while ((pos = s.find(sub, pos)) != std::string::npos) {
                n++;
                pos += sub.size();
            }
            return n;
        }

        inline bool startswith(std::string_view s, const std::string& prefix) {
            return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
        }

        inline bool endswith(std::string_view s, const std::string& suffix) {
            return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        // ---------------------------------------------------------------
        // `re` module support, backed by PCRE2 (a real backtracking regex
        // engine -- supports lookahead, lookbehind, backreferences, etc.,
        // unlike std::regex's ECMAScript grammar in this libstdc++ build,
        // which was used here previously and doesn't support lookbehind).
        // See hipy/lib/re.py for exactly what's covered API-wise. The
        // pattern is always a compile-time constant (see hipy/lib/re.py);
        // the generated code constructs one `static const CompiledPattern`
        // per call site, compiled once on first execution and reused.
        // ---------------------------------------------------------------
        class CompiledPattern {
        public:
            explicit CompiledPattern(const char* pattern) {
                int errornumber;
                PCRE2_SIZE erroroffset;
                code_ = pcre2_compile((PCRE2_SPTR) pattern, PCRE2_ZERO_TERMINATED, 0,
                                      &errornumber, &erroroffset, nullptr);
                if (!code_) {
                    PCRE2_UCHAR buf[256];
                    pcre2_get_error_message(errornumber, buf, sizeof(buf));
                    throw std::runtime_error(std::string("regex compile error at offset ") +
                                             std::to_string(erroroffset) + ": " + (char*) buf +
                                             " (pattern: " + pattern + ")");
                }
                // Best-effort JIT compile; if it fails (e.g. JIT not
                // supported on this platform) pcre2_match still works
                // fine via the interpreter, just slower.
                pcre2_jit_compile(code_, PCRE2_JIT_COMPLETE);
            }
            ~CompiledPattern() { pcre2_code_free(code_); }
            CompiledPattern(const CompiledPattern&) = delete;
            CompiledPattern& operator=(const CompiledPattern&) = delete;

            pcre2_code* code() const { return code_; }

        private:
            pcre2_code* code_;
        };

        namespace detail {
            // Group 1's [start, end) offsets for the match currently held
            // in match_data, or std::nullopt if the pattern has no group
            // 1 or it didn't participate in this match (e.g. inside an
            // alternation branch that wasn't taken).
            inline std::optional<std::pair<PCRE2_SIZE, PCRE2_SIZE>> group1_span(pcre2_match_data* match_data) {
                uint32_t ovec_count = pcre2_get_ovector_count(match_data);
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                if (ovec_count > 1 && ovector[2] != PCRE2_UNSET) {
                    return std::make_pair(ovector[2], ovector[3]);
                }
                return std::nullopt;
            }
        }

        inline bool re_test(std::string_view s, const CompiledPattern& pat) {
            pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(pat.code(), nullptr);
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), 0, 0, match_data, nullptr);
            pcre2_match_data_free(match_data);
            return rc > 0;
        }

        inline int64_t re_match_group1_start(std::string_view s, int64_t pos, const CompiledPattern& pat) {
            if (pos < 0 || (size_t) pos > s.size()) {
                return -1;
            }
            pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(pat.code(), nullptr);
            // PCRE2_ANCHORED forces the match to begin exactly at `pos`,
            // matching Python's Pattern.match(text, pos) semantics (as
            // opposed to search(), which tries every later position too).
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), (PCRE2_SIZE) pos,
                                 PCRE2_ANCHORED, match_data, nullptr);
            int64_t result = -1;
            if (rc > 0) {
                if (auto span = detail::group1_span(match_data)) {
                    result = (int64_t) span->first;
                }
                // else: matched, but the pattern has no group 1 (or it
                // didn't participate) -- same -1 as the old std::regex
                // version returned in that case.
            }
            pcre2_match_data_free(match_data);
            return result;
        }

        inline std::string re_sub_group1(std::string_view s, const CompiledPattern& pat, const std::string& repl) {
            // PCRE2_SUBSTITUTE_GLOBAL replaces every match, matching
            // Python's re.sub default (count=0, i.e. unlimited). PCRE2's
            // own replacement syntax ($1, ${1}, $$ for a literal '$') is
            // what hipy/cppbackend/__init__.py's _python_repl_to_ecma
            // already translates Python's \g<1>/\1 style into (it was
            // originally written for std::regex_replace's identical
            // ECMAScript $1 syntax, and PCRE2 uses the same syntax here).
            //
            // Starts with a reasonably-sized stack buffer and retries
            // with a heap buffer sized to fit if PCRE2 reports the output
            // didn't fit (PCRE2_SUBSTITUTE_OVERFLOW_LENGTH makes it report
            // the *required* length in that case rather than just
            // failing), rather than assuming a fixed size is always
            // enough.
            PCRE2_UCHAR stackbuf[4096];
            PCRE2_SIZE outlen = sizeof(stackbuf) / sizeof(PCRE2_UCHAR);
            uint32_t options = PCRE2_SUBSTITUTE_GLOBAL | PCRE2_SUBSTITUTE_OVERFLOW_LENGTH;
            int rc = pcre2_substitute(pat.code(), (PCRE2_SPTR) s.data(), s.size(), 0, options,
                                      nullptr, nullptr, (PCRE2_SPTR) repl.data(), repl.size(),
                                      stackbuf, &outlen);
            if (rc == PCRE2_ERROR_NOMEMORY) {
                std::vector<PCRE2_UCHAR> heapbuf(outlen);
                rc = pcre2_substitute(pat.code(), (PCRE2_SPTR) s.data(), s.size(), 0, options,
                                      nullptr, nullptr, (PCRE2_SPTR) repl.data(), repl.size(),
                                      heapbuf.data(), &outlen);
                if (rc < 0) {
                    throw HipyError("regex substitution failed");
                }
                return std::string((char*) heapbuf.data(), outlen);
            }
            if (rc < 0) {
                throw HipyError("regex substitution failed");
            }
            return std::string((char*) stackbuf, outlen);
        }

        // Fills `result` in place -- see split_into above for why this
        // exists separately from the boxed wrapper below: it lets the
        // boxed=False/escape-analysis-safe codegen path fill caller-owned
        // stack storage directly, with no heap allocation or refcounting.
        inline void re_findall_group1_into(std::vector<std::string>& result, std::string_view s, const CompiledPattern& pat) {
            // Mirrors Python's re.findall with zero or one capture group:
            // with one group, yields the captured text per match; with
            // none, yields the whole match per match. Advances past each
            // match the same way Python's own findall/finditer do,
            // including the "step forward by one code unit after a
            // zero-length match" rule that keeps it from looping forever
            // on a pattern like `x*`.
            pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(pat.code(), nullptr);
            PCRE2_SIZE offset = 0;
            while (offset <= s.size()) {
                int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), offset, 0, match_data, nullptr);
                if (rc <= 0) break;
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                // emplace_back (direct-init), not push_back (copy-init):
                // s.substr(...) on a std::string_view `s` returns another
                // std::string_view, and std::string's constructor from
                // std::string_view is deliberately explicit (see
                // builtin::string::substr's comment above) -- push_back
                // would need an implicit conversion that doesn't exist.
                if (auto span = detail::group1_span(match_data)) {
                    result.emplace_back(s.substr(span->first, span->second - span->first));
                } else {
                    result.emplace_back(s.substr(ovector[0], ovector[1] - ovector[0]));
                }
                PCRE2_SIZE match_end = ovector[1];
                offset = (match_end == offset) ? match_end + 1 : match_end;
            }
            pcre2_match_data_free(match_data);
        }

        inline builtin::ref_ptr<std::vector<std::string>> re_findall_group1(std::string_view s, const CompiledPattern& pat) {
            std::vector<std::string> result;
            re_findall_group1_into(result, s, pat);
            return builtin::make_ref<std::vector<std::string>>(std::move(result));
        }

        inline std::string lower(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            return s;
        }

        inline std::string upper(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), ::toupper);
            return s;
        }

        inline std::string substr(std::string_view s, int64_t start, int64_t end) {
            start = std::min(start, (int64_t) s.size());
            return std::string(s.substr(start, end - start));
        }

        // Same slicing as substr() above, but returns a std::string_view
        // into `s`'s own existing buffer instead of allocating a new
        // std::string -- only emitted by hipy/cppbackend/__init__.py's
        // "scalar.string.substr" case when hipy/opt/view_analysis.py has
        // proven it safe (every use of the result is view-safe, and the
        // source `s` is pinned against move-on-last-use for the rest of
        // the function -- see that module's docstring). `s` itself is
        // taken by std::string_view so this composes: slicing a view
        // returns a view into the same ultimate buffer, not a copy of
        // the intermediate view.
        inline std::string_view substr_view(std::string_view s, int64_t start, int64_t end) {
            start = std::min(start, (int64_t) s.size());
            return s.substr(start, end - start);
        }

        inline bool contains(std::string_view s, std::string pattern) {
            return s.find(pattern) != std::string::npos;
        }

        inline std::string at(std::string_view s, int64_t pos) {
            if (pos < 0 || static_cast<size_t>(pos) >= s.size()) {
                throw HipyError("string index out of range");
            }
            return std::string(1, s[static_cast<size_t>(pos)]);
        }

        // Concatenation of two (possibly view) strings into a brand-new
        // owned std::string -- std::string_view deliberately has no
        // operator+, so "scalar.string.concatenate" can't just emit
        // `a+b` once either operand might be a view (see
        // hipy/opt/view_analysis.py's whitelist). Reads both operands
        // (never stashes a reference to either), so it's safe to feed
        // from a view on both sides; the result is always a fresh owned
        // string, which is itself a materialization point -- a view fed
        // into concat() never escapes through the result.
        inline std::string concat(std::string_view a, std::string_view b) {
            std::string result;
            result.reserve(a.size() + b.size());
            result.append(a);
            result.append(b);
            return result;
        }

        // Same result as concat(a, b), but takes `a` as an owned,
        // caller-proven-dead std::string&& and grows it in place with
        // operator+= instead of allocating a brand-new buffer --
        // hipy/cppbackend/__init__.py's "scalar.string.concatenate"
        // codegen case only ever calls this when its own last-use
        // analysis has proven the left operand is never read again
        // (maybe_move), so reusing its buffer can never be observed by
        // anyone else. This is the difference between an O(current
        // length) allocate-and-copy and an amortized O(b.size()) append
        // for every step of a left-to-right accumulation (str.join,
        // repeated `res = res + piece` loops) -- the single biggest
        // recurring cost in that shape of code. Only ever called with an
        // owned string for `a` (never a view: _expensive_to_copy returns
        // False for StringType(view=True), so maybe_move never fires on
        // one), so there is always a real, exclusively-owned buffer here
        // to grow -- unlike concat() above, which must stay
        // view-tolerant on both sides.
        inline std::string concat_move(std::string&& a, std::string_view b) {
            a.append(b);
            return std::move(a);
        }

        // Replaces the inline `std::stoll` previously emitted directly by
        // the code generator for "scalar.int.from_string". Takes
        // std::string_view rather than const std::string& specifically
        // so a view produced by substr_view() above (see
        // hipy/opt/view_analysis.py) can be parsed directly, with no
        // intermediate owned-string materialization -- std::string
        // already converts implicitly to std::string_view, so every
        // existing std::string call site keeps compiling unchanged.
        // std::from_chars works on a plain pointer+length range (no
        // null terminator required, unlike std::stoll) and reports
        // failure via an error code instead of throwing, which is also
        // simply cheaper than std::stoll's try/catch on the common
        // well-formed-input path.
        // Non-throwing core: false on a malformed or out-of-range literal.
        inline bool try_int_from_string(std::string_view s, int64_t& out) {
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            return ec == std::errc() && ptr == s.data() + s.size();
        }

        inline int64_t int_from_string(std::string_view s) {
            int64_t v;
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec == std::errc::invalid_argument || ptr != s.data() + s.size()) {
                throw HipyError("invalid literal for int(): '" + std::string(s) + "'");
            }
            if (ec == std::errc::result_out_of_range) {
                throw HipyError("int() literal out of range: '" + std::string(s) + "'");
            }
            return v;
        }

        inline int64_t find(std::string_view str, const std::string& sub, int64_t start, int64_t end) {
            auto pos = str.find(sub, start);
            if (pos == std::string::npos || pos + sub.size() > end) {
                return -1;
            } else {
                return pos;
            }
        }

        inline int64_t rfind(std::string_view str, const std::string& sub, int64_t start, int64_t end) {
            end -= sub.size();
            if (end < 0) end = 0;
            auto pos = str.rfind(sub, end);
            if (pos == std::string::npos || pos < start) {
                return -1;
            } else {
                return pos;
            }
        }

        inline std::string replace(std::string_view str, const std::string& oldVal, const std::string& newVal) {
            auto len = oldVal.size();
            std::string output(str);
            size_t pos = output.find(oldVal);
            while (pos != std::string::npos) {
                output.replace(pos, len, newVal);
                pos = output.find(oldVal);
            }
            return output;
        }
    }
    builtin::ref_ptr<std::vector<std::string>> read_file_to_lines(const std::string& filename) {
        // Open the file
        std::ifstream file(filename);

        // Check if the file is opened successfully
        if (!file.is_open()) {
            std::cerr << "Error opening file: " << filename << std::endl;
            return nullptr;
        }

        // Create a vector to store lines
        auto lines = builtin::make_ref<std::vector<std::string>>();

        // Read file line by line
        std::string line;
        while (std::getline(file, line)) {
            lines->push_back(line);
        }

        // Close the file
        file.close();

        return lines;
    }
}
namespace std {
    template<typename... T>
    struct hash<std::tuple<T...>> {
        size_t operator()(const std::tuple<T...>& t) const {
            return hash_combine(t);
        }

    private:
        // Hash combining function for tuple elements
        template<std::size_t I = 0, typename... Ts>
        static typename std::enable_if<I == sizeof...(Ts), size_t>::type
        hash_combine(const std::tuple<Ts...>& t) {
            return 0;
        }

        template<std::size_t I = 0, typename... Ts>
        static typename std::enable_if<I < sizeof...(Ts), size_t>::type
        hash_combine(const std::tuple<Ts...>& t) {
            size_t seed = std::hash<typename std::tuple_element<I, std::tuple<Ts...>>::type>{}(std::get<I>(t));
            return seed ^ hash_combine<I + 1>(t);
        }
    };
}
#endif //BUILTIN_H