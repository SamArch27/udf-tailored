#ifndef BUILTIN_H
#define BUILTIN_H
#include "json.h"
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
    inline void json_loads_list_str_into(std::vector<std::string>& result, const std::string& s) {
        // nlohmann::json::parse throws its own exception type internally;
        // caught here and re-thrown as our own HipyError so every HiPy
        // failure -- JSON-related or not -- is the same exception type.
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            throw HipyError("json.loads: malformed JSON");
        }
        if (!parsed.is_array()) {
            throw HipyError("json.loads: expected a JSON array, got a different JSON type");
        }
        result.reserve(parsed.size());
        for (const auto& element : parsed) {
            if (!element.is_string()) {
                throw HipyError("json.loads: expected every array element to be a JSON string");
            }
            result.push_back(element.get<std::string>());
        }
    }

    inline builtin::ref_ptr<std::vector<std::string>> json_loads_list_str(const std::string& s) {
        auto result = builtin::make_ref<std::vector<std::string>>();
        json_loads_list_str_into(*result, s);
        return result;
    }

    // Specialized json.dumps: takes list[str] and serializes it to a JSON
    // array string, with standard JSON string escaping (quotes, backslashes,
    // control characters, etc.) handled by nlohmann::json for each element.
    //
    // nlohmann::json's own dump() is fully compact ("[\"a\",\"b\"]"), but
    // Python's json.dumps default separators are (", ", ": ") -- i.e. a
    // space after every comma (and colon, for objects) even without
    // indent=. To match CPython's actual output byte-for-byte, this joins
    // the per-element dumps with ", " by hand rather than calling dump()
    // on the whole array.
    inline std::string json_dumps_list_str(const builtin::ref_ptr<std::vector<std::string>>& list) {
        std::string result = "[";
        bool first = true;
        for (const auto& s : *list) {
            if (!first) {
                result += ", ";
            }
            first = false;
            result += nlohmann::json(s).dump();
        }
        result += "]";
        return result;
    }

    // One-element counterpart to json_dumps_list_str above: JSON-quote/
    // escape a single string (the same nlohmann::json(s).dump() used per
    // element there). hipy/lib/json.py's dumps() is written as a plain
    // traced for loop that calls this once per list element rather than
    // calling json_dumps_list_str on the whole list, specifically so that
    // when its input is itself a comprehension/genexp result, HiPy's
    // generic loop-fusion pass (hipy/opt/list_patterns.py) can fuse the
    // two loops and skip materializing the intermediate list -- this
    // leaf is the only genuinely new C++ that took, everything else is
    // the existing str.join-shaped accumulation loop.
    inline std::string json_dumps_str_escape(const std::string& s) {
        return nlohmann::json(s).dump();
    }

    // Specialized json.loads: like json_loads_list_str above, but for a
    // flat JSON *object* whose values are all strings -- e.g.
    // {"a": "b", "c": "d"} -- rather than an array. Same rationale: a
    // static dict[str,str] type is all HiPy can give this without a much
    // larger variant/union-typing effort, so this rejects (sets an error)
    // anything that isn't shaped that way, same as the list[str] version.
    // Fills `result` (assumed empty) in place -- see
    // json_loads_list_str_into above for the rationale.
    inline void json_loads_dict_str_str_into(std::unordered_map<std::string, std::string>& result, const std::string& s) {
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            throw HipyError("json.loads: malformed JSON");
        }
        if (!parsed.is_object()) {
            throw HipyError("json.loads: expected a JSON object, got a different JSON type");
        }
        for (auto& [key, value] : parsed.items()) {
            if (!value.is_string()) {
                throw HipyError("json.loads: expected every object value to be a JSON string");
            }
            result[key] = value.get<std::string>();
        }
    }

    inline builtin::ref_ptr<std::unordered_map<std::string, std::string>> json_loads_dict_str_str(const std::string& s) {
        auto result = builtin::make_ref<std::unordered_map<std::string, std::string>>();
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
    inline builtin::ref_ptr<std::vector<builtin::ref_ptr<std::unordered_map<std::string, std::string>>>>
    json_loads_list_dict_str_str(const std::string& s) {
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            throw HipyError("json.loads: malformed JSON");
        }
        if (!parsed.is_array()) {
            throw HipyError("json.loads: expected a JSON array, got a different JSON type");
        }
        auto result = builtin::make_ref<std::vector<builtin::ref_ptr<std::unordered_map<std::string, std::string>>>>();
        result->reserve(parsed.size());
        for (const auto& element : parsed) {
            if (!element.is_object()) {
                throw HipyError("json.loads: expected every array element to be a JSON object");
            }
            auto obj = builtin::make_ref<std::unordered_map<std::string, std::string>>();
            for (auto& [key, value] : element.items()) {
                if (!value.is_string()) {
                    throw HipyError("json.loads: expected every object value to be a JSON string");
                }
                (*obj)[key] = value.get<std::string>();
            }
            result->push_back(obj);
        }
        return result;
    }

    // Specialized json.loads: a JSON array of arrays, each inner array's
    // elements all strings -- e.g. [["a","1"],["b","2"]] -- i.e.
    // list[list[str]]. Companion to json_loads_list_str above (same
    // rationale), added for jaccard's `type(x) == list` branch, where
    // each outer-array element is itself treated as a nested list.
    inline builtin::ref_ptr<std::vector<builtin::ref_ptr<std::vector<std::string>>>>
    json_loads_list_list_str(const std::string& s) {
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            throw HipyError("json.loads: malformed JSON");
        }
        if (!parsed.is_array()) {
            throw HipyError("json.loads: expected a JSON array, got a different JSON type");
        }
        auto result = builtin::make_ref<std::vector<builtin::ref_ptr<std::vector<std::string>>>>();
        result->reserve(parsed.size());
        for (const auto& element : parsed) {
            if (!element.is_array()) {
                throw HipyError("json.loads: expected every array element to be a JSON array");
            }
            auto inner = builtin::make_ref<std::vector<std::string>>();
            inner->reserve(element.size());
            for (const auto& item : element) {
                if (!item.is_string()) {
                    throw HipyError("json.loads: expected every inner array element to be a JSON string");
                }
                inner->push_back(item.get<std::string>());
            }
            result->push_back(inner);
        }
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
        inline std::string strip(const std::string& arg) {
            return std::string(trim(arg));
        }
        inline std::string rstrip(const std::string& arg) {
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
        inline int64_t count(const std::string& s, const std::string& sub) {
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

        inline bool startswith(const std::string& s, const std::string& prefix) {
            return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
        }

        inline bool endswith(const std::string& s, const std::string& suffix) {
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

        inline bool re_test(const std::string& s, const CompiledPattern& pat) {
            pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(pat.code(), nullptr);
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), 0, 0, match_data, nullptr);
            pcre2_match_data_free(match_data);
            return rc > 0;
        }

        inline int64_t re_match_group1_start(const std::string& s, int64_t pos, const CompiledPattern& pat) {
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

        inline std::string re_sub_group1(const std::string& s, const CompiledPattern& pat, const std::string& repl) {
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

        inline builtin::ref_ptr<std::vector<std::string>> re_findall_group1(const std::string& s, const CompiledPattern& pat) {
            // Mirrors Python's re.findall with zero or one capture group:
            // with one group, yields the captured text per match; with
            // none, yields the whole match per match. Advances past each
            // match the same way Python's own findall/finditer do,
            // including the "step forward by one code unit after a
            // zero-length match" rule that keeps it from looping forever
            // on a pattern like `x*`.
            std::vector<std::string> result;
            pcre2_match_data* match_data = pcre2_match_data_create_from_pattern(pat.code(), nullptr);
            PCRE2_SIZE offset = 0;
            while (offset <= s.size()) {
                int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), offset, 0, match_data, nullptr);
                if (rc <= 0) break;
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                if (auto span = detail::group1_span(match_data)) {
                    result.push_back(s.substr(span->first, span->second - span->first));
                } else {
                    result.push_back(s.substr(ovector[0], ovector[1] - ovector[0]));
                }
                PCRE2_SIZE match_end = ovector[1];
                offset = (match_end == offset) ? match_end + 1 : match_end;
            }
            pcre2_match_data_free(match_data);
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

        inline std::string substr(const std::string& s, int64_t start, int64_t end) {
            start = std::min(start, (int64_t) s.size());
            return std::string(s.substr(start, end - start));
        }

        inline bool contains(const std::string& s, std::string pattern) {
            return s.find(pattern) != std::string::npos;
        }

        inline std::string at(const std::string& s, int64_t pos) {
            if (pos < 0 || static_cast<size_t>(pos) >= s.size()) {
                throw HipyError("string index out of range");
            }
            return std::string(1, s[static_cast<size_t>(pos)]);
        }

        // Replaces the inline `std::stoll` previously emitted directly by
        // the code generator for "scalar.int.from_string". std::stoll
        // throws std::invalid_argument / std::out_of_range internally;
        // caught here and re-thrown as HipyError so callers only ever see
        // HiPy's own exception type.
        inline int64_t int_from_string(const std::string& s) {
            try {
                size_t consumed = 0;
                int64_t v = std::stoll(s, &consumed);
                if (consumed != s.size()) {
                    throw HipyError("invalid literal for int(): '" + s + "'");
                }
                return v;
            } catch (const std::invalid_argument&) {
                throw HipyError("invalid literal for int(): '" + s + "'");
            } catch (const std::out_of_range&) {
                throw HipyError("int() literal out of range: '" + s + "'");
            }
        }

        inline int64_t find(const std::string& str, const std::string& sub, int64_t start, int64_t end) {
            auto pos = str.find(sub, start);
            if (pos == std::string::npos || pos + sub.size() > end) {
                return -1;
            } else {
                return pos;
            }
        }

        inline int64_t rfind(const std::string& str, const std::string& sub, int64_t start, int64_t end) {
            end -= sub.size();
            if (end < 0) end = 0;
            auto pos = str.rfind(sub, end);
            if (pos == std::string::npos || pos < start) {
                return -1;
            } else {
                return pos;
            }
        }

        inline std::string replace(const std::string& str, const std::string& oldVal, const std::string& newVal) {
            auto len = oldVal.size();
            std::string output = str;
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