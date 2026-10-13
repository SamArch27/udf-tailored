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
#include <memory>
#include <charconv>
#include <cmath>
#include <cstdlib>

#include "datastructures.h"

namespace {
    // taken from
    // https://stackoverflow.com/questions/1798112/removing-leading-and-trailing-spaces-from-a-string
    // What Python's str methods (strip, split, ...) treat as whitespace, among ASCII
    // characters: C's isspace set plus the four "separator" controls U+001C..U+001F.
    // (Non-ASCII whitespace exists too; see builtin::string::require_ascii.)
    static constexpr std::string_view hipy_ascii_whitespace = " \t\n\r\f\v\x1c\x1d\x1e\x1f";

    inline std::string_view ltrim(std::string_view str) {
        const auto pos(str.find_first_not_of(hipy_ascii_whitespace));
        str.remove_prefix(std::min(pos, str.length()));
        return str;
    }

    inline std::string_view rtrim(std::string_view str) {
        const auto pos(str.find_last_not_of(hipy_ascii_whitespace));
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
    // ---------------------------------------------------------------------
    // Typed JSON handles (hipy/lib/json.py's json_list / json_dict, created by
    // hipy/speculative.py's compile_typed).
    //
    // json.loads parses the whole text -- so malformed JSON is found exactly where Python
    // finds it -- and returns a handle: a simdjson::dom::element, i.e. a pointer into the parsed
    // document. Nothing is converted, copied or type-checked up front. The compiled UDF was
    // typed as if the document had a given shape (list[dict[str,str]], ...); each operation on a
    // handle checks only the one value it touches against that shape:
    //
    //   * a handle used as a list must be a JSON array, one used as a dict a JSON object;
    //   * a value read where the shape says `str` must be a JSON string.
    //
    // A value that is not what the shape says requests the CPython fallback
    // (builtin_commons.h's hipy_request_fallback) and the operation returns an empty stand-in
    // (no elements / no keys / ""), so the compiled code can run on harmlessly until its result
    // is thrown away. Parts of the document the UDF never reads are never looked at, so they
    // can have any type.
    //
    // A handle is valid until the parser that produced it parses again. Each json.loads call
    // site owns one (thread_local) parser; the backend only allows such a call site where it
    // runs at most once per UDF call.
    // ---------------------------------------------------------------------
    struct JsonSentinels {
        simdjson::dom::parser parser;
        simdjson::dom::element null_element;    // stand-in for "no such value": mismatches every shape
        simdjson::dom::array empty_array;
        simdjson::dom::object empty_object;
        JsonSentinels() {
            // (cannot fail: the text is fixed)
            simdjson::dom::element doc, second, third;
            bool failed = parser.parse(std::string("[null,[],{}]")).get(doc) || doc.at(0).get(null_element)
                          || doc.at(1).get(second) || doc.at(2).get(third)
                          || second.get_array().get(empty_array) || third.get_object().get(empty_object);
            if (failed) throw HipyError("json sentinels");
        }
    };

    inline const JsonSentinels& json_sentinels() {
        static const JsonSentinels sentinels;
        return sentinels;
    }

    inline simdjson::dom::element json_null_element() {
        return json_sentinels().null_element;
    }

    inline simdjson::dom::array json_array(simdjson::dom::element e) {
        simdjson::dom::array a;
        if (e.get_array().get(a)) {
            hipy_request_fallback();
            return json_sentinels().empty_array;
        }
        return a;
    }

    inline simdjson::dom::object json_object(simdjson::dom::element e) {
        simdjson::dom::object o;
        if (e.get_object().get(o)) {
            hipy_request_fallback();
            return json_sentinels().empty_object;
        }
        return o;
    }

    // Nesting deeper than this is left to CPython. Python's json scanner recurses once per
    // level and gives up (RecursionError) at a depth that depends on the Python version and on
    // how deep the call stack already is -- around 1000 before Python 3.12 -- while simdjson
    // would accept up to 1024. A modest bound keeps well clear of that question.
    inline constexpr size_t hipy_json_max_depth = 256;

    // Parse `s` with the call site's parser. `root_is_list`: the speculated root type.
    //
    // A text simdjson refuses goes to CPython, which is then right by definition (Python's
    // json accepts some things simdjson does not: NaN, Infinity, lone surrogates). The other
    // direction needs care: what simdjson accepts must mean the same to Python. Two cases are
    // known and handled here -- a leading byte-order mark (simdjson skips it, Python refuses
    // it) and the nesting depth above; test/differential fuzzes for more.
    inline simdjson::dom::element json_loads_handle(simdjson::dom::parser& parser, const std::string& s, bool root_is_list) {
        simdjson::dom::element doc;
        bool bom = s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF && static_cast<unsigned char>(s[1]) == 0xBB
                   && static_cast<unsigned char>(s[2]) == 0xBF;
        if (!bom && parser.max_depth() != hipy_json_max_depth) {
            bom = parser.allocate(std::max<size_t>(s.size(), 64), hipy_json_max_depth) != simdjson::SUCCESS;   // (once per parser)
        }
        if (bom || parser.parse(s).get(doc)) {
            hipy_request_fallback();
            return json_null_element();
        }
        if (root_is_list ? !doc.is_array() : !doc.is_object()) {
            hipy_request_fallback();
        }
        return doc;
    }

    // The value of a handle as T: a handle stays a handle (checked when it is used), a
    // std::string must be a JSON string.
    template<class T> T json_as(simdjson::dom::element e);

    template<> inline simdjson::dom::element json_as<simdjson::dom::element>(simdjson::dom::element e) {
        return e;
    }

    template<> inline std::string json_as<std::string>(simdjson::dom::element e) {
        std::string_view sv;
        if (e.get_string().get(sv)) {
            hipy_request_fallback();
            return std::string();
        }
        return std::string(sv);
    }

    // A std::string_view into the parsed document (hipy/opt/stream_producers.py's apply_views: a
    // loop body that only reads the string), valid as long as the document is.
    template<> inline std::string_view json_as<std::string_view>(simdjson::dom::element e) {
        std::string_view sv;
        if (e.get_string().get(sv)) {
            hipy_request_fallback();
            return std::string_view();
        }
        return sv;
    }

    // heapq.nlargest(n, d, key=d.get) for a dict d: calls f(key) for the n keys with the largest
    // values, largest first, ties in the dict's (insertion) order -- CPython's nlargest is stable
    // -- nothing for n <= 0; stops early when f returns false. The key is d's own, valid while d
    // is unchanged.
    template <class Map, class F>
    inline void top_n_keys_by_value_for_each(const Map& d, int64_t n, F&& f) {
        std::vector<std::pair<typename Map::mapped_type, size_t>> pairs;
        pairs.reserve(d.size());
        size_t pos = 0;
        for (auto& kv : d) pairs.emplace_back(kv.second, pos++);
        int64_t k = std::max<int64_t>(0, std::min<int64_t>(n, (int64_t) pairs.size()));
        std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
            [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        auto entries = d.begin();
        for (int64_t i = 0; i < k; i++) {
            if (!f((entries + pairs[i].second)->first)) return;
        }
    }

    // len(list). simdjson's array::size() saturates at 0xFFFFFF.
    inline int64_t json_list_len(simdjson::dom::element e) {
        simdjson::dom::array a = json_array(e);
        size_t n = a.size();
        if (n == 0xFFFFFF) {
            n = 0;
            for (auto x : a) { (void) x; n++; }
        }
        return static_cast<int64_t>(n);
    }

    // list[i] for i >= 0 (the caller normalizes negative indices); false when out of range.
    inline bool json_list_at(simdjson::dom::element e, int64_t i, simdjson::dom::element& out) {
        if (i < 0) return false;
        for (auto x : json_array(e)) {
            if (i-- == 0) { out = x; return true; }
        }
        return false;
    }

    // dict[key] / key in dict. A repeated key means its last value, as in Python.
    inline bool json_dict_find(simdjson::dom::element e, std::string_view key, simdjson::dom::element& out) {
        bool found = false;
        for (auto field : json_object(e)) {
            if (field.key == key) { out = field.value; found = true; }
        }
        return found;
    }

    inline bool json_dict_contains(simdjson::dom::element e, std::string_view key) {
        simdjson::dom::element ignored;
        return json_dict_find(e, key, ignored);
    }

    // (found, value) in one scan, for dict.get.
    inline std::tuple<bool, simdjson::dom::element> json_dict_lookup(simdjson::dom::element e, std::string_view key) {
        simdjson::dom::element value = json_null_element();
        bool found = json_dict_find(e, key, value);
        return std::make_tuple(found, value);
    }

    // Calls f(key, value) once per distinct key, the way Python's dict would hold the object:
    // a repeated key keeps the position of its first occurrence and the value of its last.
    template<class F> void json_dict_for_each(simdjson::dom::element e, F&& f) {
        simdjson::dom::object o = json_object(e);
        const size_t n = o.size();
        if (n <= 32) {
            // few fields (the common case): quadratic, nothing allocated
            for (auto i = o.begin(); i != o.end(); ++i) {
                bool seen_before = false;
                for (auto j = o.begin(); j != i; ++j) {
                    if (j.key() == i.key()) { seen_before = true; break; }
                }
                if (seen_before) continue;
                simdjson::dom::element value = i.value();
                auto j = i;
                for (++j; j != o.end(); ++j) {
                    if (j.key() == i.key()) value = j.value();
                }
                f(i.key(), value);
            }
            return;
        }
        std::vector<std::pair<std::string_view, simdjson::dom::element>> fields;
        std::unordered_map<std::string_view, size_t> position;
        for (auto field : o) {
            auto [it, inserted] = position.try_emplace(field.key, fields.size());
            if (inserted) fields.emplace_back(field.key, field.value);
            else fields[it->second].second = field.value;
        }
        for (auto& [key, value] : fields) f(key, value);
    }

    // len(dict): the number of distinct keys.
    inline int64_t json_dict_len(simdjson::dom::element e) {
        int64_t n = 0;
        json_dict_for_each(e, [&](std::string_view, simdjson::dom::element) { n++; });
        return n;
    }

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

    // Decodes one UTF-8 code point starting at s[i] and advances i past it. Returns false
    // (advancing one byte) if the bytes there are not a well-formed encoding of a Unicode
    // scalar value -- something a Python str can never hold.
    inline bool utf8_next(std::string_view s, size_t& i, uint32_t& cp) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { cp = c; i += 1; return true; }
        int len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (len == 0 || i + len > s.size()) { i += 1; return false; }
        cp = c & (0xFF >> (len + 1));
        for (int k = 1; k < len; k++) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) { i += 1; return false; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        static const uint32_t smallest[] = {0, 0, 0x80, 0x800, 0x10000};
        if (cp < smallest[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) { i += 1; return false; }
        i += len;
        return true;
    }

    // JSON-quotes/escapes a single string exactly the way Python's json.dumps does with its
    // defaults (ensure_ascii=True): '"' and '\\' backslash-escaped, the short escapes for
    // \b \f \n \r \t, printable ASCII (U+0020..U+007E) as is, and every other character as a
    // lowercase-hex \uXXXX escape -- a surrogate pair for characters above U+FFFF. So the
    // output is pure ASCII. simdjson has no serializer, so this is done by hand; shared by
    // json_dumps_str_escape and json_dumps_list_str below so the two can't drift apart.
    // Bytes that are not valid UTF-8 (no Python str holds them) request the CPython fallback.
    inline void json_escape_string_into(std::string& out, std::string_view s) {
        static const char hexdigits[] = "0123456789abcdef";
        auto escape_unit = [&](uint32_t u) {
            out += "\\u";
            out.push_back(hexdigits[(u >> 12) & 0xF]);
            out.push_back(hexdigits[(u >> 8) & 0xF]);
            out.push_back(hexdigits[(u >> 4) & 0xF]);
            out.push_back(hexdigits[u & 0xF]);
        };
        out.push_back('"');
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c >= 0x20 && c <= 0x7E && c != '"' && c != '\\') {
                out.push_back(static_cast<char>(c));
                i++;
                continue;
            }
            switch (c) {
                case '"': out += "\\\""; i++; continue;
                case '\\': out += "\\\\"; i++; continue;
                case '\b': out += "\\b"; i++; continue;
                case '\f': out += "\\f"; i++; continue;
                case '\n': out += "\\n"; i++; continue;
                case '\r': out += "\\r"; i++; continue;
                case '\t': out += "\\t"; i++; continue;
                default: break;
            }
            uint32_t cp;
            if (!utf8_next(s, i, cp)) {
                hipy_request_fallback();
                out.push_back('?');
            } else if (cp >= 0x10000) {
                cp -= 0x10000;
                escape_unit(0xD800 + (cp >> 10));
                escape_unit(0xDC00 + (cp & 0x3FF));
            } else {
                escape_unit(cp);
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
    inline std::string json_dumps_str_escape(std::string_view s) {
        std::string result;
        json_escape_string_into(result, s);
        return result;
    }

    // acc + json.dumps(x) for a str x (hipy/opt/string_peepholes.py): escapes x straight onto
    // the end of acc (moved in when it is not used again) instead of into a temporary.
    inline std::string concat_json_escaped(std::string acc, std::string_view s) {
        json_escape_string_into(acc, s);
        return acc;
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

    // int(x) of a float: truncation; OverflowError for an infinity and ValueError for a NaN. A
    // finite value beyond 64 bits is a Python int the compiled code cannot hold: CPython's row.
    inline int64_t float_to_int(double x) {
        if (!std::isfinite(x)) throw HipyError("cannot convert float infinity or NaN to integer");
        if (x >= 9223372036854775808.0 || x < -9223372036854775808.0) {
            hipy_request_fallback();
            return 0;
        }
        return static_cast<int64_t>(x);
    }

    // + - * on Python ints never overflow; 64-bit ones do. An overflowing result is one the
    // compiled code cannot hold: CPython's row (used by code compiled with a Python fallback).
    inline int64_t int_add_checked(int64_t a, int64_t b) {
        int64_t r;
        if (__builtin_add_overflow(a, b, &r)) { hipy_request_fallback(); return 0; }
        return r;
    }
    inline int64_t int_sub_checked(int64_t a, int64_t b) {
        int64_t r;
        if (__builtin_sub_overflow(a, b, &r)) { hipy_request_fallback(); return 0; }
        return r;
    }
    inline int64_t int_mul_checked(int64_t a, int64_t b) {
        int64_t r;
        if (__builtin_mul_overflow(a, b, &r)) { hipy_request_fallback(); return 0; }
        return r;
    }

    // Python's // and % on ints: the quotient is floored (C++ truncates toward zero) and the
    // remainder takes the divisor's sign. The caller has checked b != 0.
    inline int64_t py_floordiv(int64_t a, int64_t b) {
        int64_t q = a / b;
        if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
        return q;
    }

    inline int64_t py_mod(int64_t a, int64_t b) {
        int64_t r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) r += b;
        return r;
    }

    namespace string {
        // ---- text beyond ASCII ------------------------------------------------------------
        // Strings are UTF-8 bytes, and most operations on them are right for any text:
        // concatenation, comparison (UTF-8 byte order is code point order), searching for,
        // splitting on or replacing a non-empty substring, joining. The ones that are not --
        // anything that counts or addresses characters (indexing, slicing, find's result), maps
        // case, or needs to know which characters are whitespace or digits -- are only
        // implemented for ASCII. In a UDF compiled with a CPython fallback
        // (hipy/speculative.py's compile_typed) those operations call require_ascii first, so
        // other text is answered by CPython instead of being answered wrongly.
        inline bool is_ascii(std::string_view s) {
            for (unsigned char c : s) {
                if (c >= 0x80) return false;
            }
            return true;
        }

        inline void require_ascii(std::string_view s) {
            if (!is_ascii(s)) hipy_request_fallback();
        }

        // For s[i] / s[:n]: byte offsets below n are character offsets iff the first n bytes
        // are ASCII (then nothing before or at the position is a multi-byte character).
        inline void require_ascii_prefix(std::string_view s, int64_t n) {
            if (n > 0) require_ascii(s.substr(0, std::min(static_cast<size_t>(n), s.size())));
        }

        // len(s): the number of characters (code points), exact for any well-formed UTF-8.
        inline int64_t char_length(std::string_view s) {
            int64_t n = 0;
            for (unsigned char c : s) n += (c & 0xC0) != 0x80;
            return n;
        }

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
        // Streaming form of str.split(sep, maxsplit): calls `f(piece)` (piece: a std::string_view
        // into `s`, valid only for that call) for each piece in order, stopping early as soon as
        // `f` returns false. The single implementation behind split_into below and behind
        // cppbackend's "scalar.string.split.iter" (a `for x in s.split(sep)` loop that never
        // needs the list itself -- hipy/opt/stream_producers.py).
        template <class F>
        inline void split_for_each(std::string_view s, std::string_view pattern, int64_t maxsplit, F&& f) {
            if (pattern.empty()) throw HipyError("empty separator");    // ValueError in Python (and no progress below)
            size_t pos = 0;
            int64_t n = 0;
            while (true) {
                if (maxsplit >= 0 && n == maxsplit) {
                    f(s.substr(pos));
                    return;
                }
                auto foundPos = s.find(pattern, pos);
                if (foundPos == std::string_view::npos) {
                    f(s.substr(pos));
                    return;
                }
                if (!f(s.substr(pos, foundPos - pos))) return;
                n++;
                pos = foundPos + pattern.size();
            }
        }

        // s.split(sep, maxsplit)[k] without the list: the k-th piece, or nullopt (IndexError)
        // when there are not that many. Scans no further than that piece.
        inline std::optional<std::string_view> split_nth(std::string_view s, std::string_view pattern, int64_t maxsplit, int64_t k) {
            std::optional<std::string_view> found;
            int64_t i = 0;
            split_for_each(s, pattern, maxsplit, [&](std::string_view piece) {
                if (i++ == k) { found = piece; return false; }
                return true;
            });
            return found;
        }

        inline void split_into(std::vector<std::string>& result, std::string_view s, std::string_view pattern, int64_t maxsplit) {
            split_for_each(s, pattern, maxsplit, [&](std::string_view piece) { result.emplace_back(piece); return true; });
        }

        inline builtin::ref_ptr<std::vector<std::string>> split(const std::string& s, const std::string& pattern,int64_t maxsplit) {
            std::vector<std::string> result;
            split_into(result, s, pattern, maxsplit);
            return builtin::make_ref<std::vector<std::string>>(std::move(result));
        }

        // Fills `result` in place -- see split_into above for why this
        // split exists separately from split_whitespace below.
        // Streaming form of str.split() (no separator), see split_for_each above.
        template <class F>
        inline void split_whitespace_for_each(std::string_view s, int64_t maxsplit, F&& f) {
            size_t pos = 0;
            size_t n = s.size();
            int64_t count = 0;
            auto is_space = [](unsigned char c) { return hipy_ascii_whitespace.find(static_cast<char>(c)) != std::string_view::npos; };
            while (pos < n) {
                while (pos < n && is_space(s[pos])) pos++;
                if (pos >= n) break;
                if (maxsplit >= 0 && count >= maxsplit) {
                    f(s.substr(pos));
                    return;
                }
                size_t start = pos;
                while (pos < n && !is_space(s[pos])) pos++;
                if (!f(s.substr(start, pos - start))) return;
                count++;
            }
        }

        inline std::optional<std::string_view> split_whitespace_nth(std::string_view s, int64_t maxsplit, int64_t k) {
            std::optional<std::string_view> found;
            int64_t i = 0;
            split_whitespace_for_each(s, maxsplit, [&](std::string_view piece) {
                if (i++ == k) { found = piece; return false; }
                return true;
            });
            return found;
        }

        inline void split_whitespace_into(std::vector<std::string>& result, std::string_view s, int64_t maxsplit) {
            split_whitespace_for_each(s, maxsplit, [&](std::string_view piece) { result.emplace_back(piece); return true; });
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
                return char_length(s) + 1;      // one per gap between characters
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
        // Streaming form of re.findall (zero or one capture group): calls `f(text)` (a
        // std::string_view into `s`, valid only for that call) for each match in order, stopping
        // early as soon as `f` returns false. Mirrors Python's findall/finditer, including the
        // "step forward by one code unit after a zero-length match" rule that keeps it from
        // looping forever on a pattern like `x*`. The single implementation behind
        // re_findall_group1_into below and cppbackend's "re.findall_group1.iter".
        template <class F>
        inline void re_findall_group1_for_each(std::string_view s, const CompiledPattern& pat, F&& f) {
            std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> md(
                pcre2_match_data_create_from_pattern(pat.code(), nullptr), &pcre2_match_data_free);
            pcre2_match_data* match_data = md.get();
            PCRE2_SIZE offset = 0;
            while (offset <= s.size()) {
                int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), offset, 0, match_data, nullptr);
                if (rc <= 0) break;
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                PCRE2_SIZE match_start = ovector[0], match_end = ovector[1];
                bool go_on;
                if (auto span = detail::group1_span(match_data)) {
                    go_on = f(s.substr(span->first, span->second - span->first));
                } else {
                    go_on = f(s.substr(match_start, match_end - match_start));
                }
                if (!go_on) break;
                offset = (match_end == offset) ? match_end + 1 : match_end;
            }
        }

        // Fills `result` in place -- lets the boxed=False/escape-analysis-safe codegen path fill
        // caller-owned stack storage directly, with no heap allocation or refcounting.
        // re.findall(p, s)[k] without the list (see split_nth).
        inline std::optional<std::string_view> re_findall_group1_nth(std::string_view s, const CompiledPattern& pat, int64_t k) {
            std::optional<std::string_view> found;
            int64_t i = 0;
            re_findall_group1_for_each(s, pat, [&](std::string_view m) {
                if (i++ == k) { found = m; return false; }
                return true;
            });
            return found;
        }

        inline void re_findall_group1_into(std::vector<std::string>& result, std::string_view s, const CompiledPattern& pat) {
            re_findall_group1_for_each(s, pat, [&](std::string_view m) { result.emplace_back(m); return true; });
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

        // A view (hipy/opt/view_analysis.py) is read once into the new string.
        inline std::string lower(std::string_view s) { return lower(std::string(s)); }
        inline std::string upper(std::string_view s) { return upper(std::string(s)); }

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
        //
        // "Malformed" here means: not an optional '-' and ASCII digits that fit 64 bits. Python's
        // int() takes more than that (surrounding whitespace, '+', '_' between digits, digits of
        // other scripts, any magnitude), so a failure also requests the CPython fallback: where
        // one exists (builtin_commons.h), CPython decides whether this really is an error.
        inline bool try_int_from_string(std::string_view s, int64_t& out) {
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            if (ec == std::errc() && ptr == s.data() + s.size()) return true;
            hipy_request_fallback();
            return false;
        }

        inline int64_t int_from_string(std::string_view s) {
            int64_t v;
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec == std::errc::invalid_argument || ptr != s.data() + s.size()) {
                hipy_request_fallback();
                throw HipyError("invalid literal for int(): '" + std::string(s) + "'");
            }
            if (ec == std::errc::result_out_of_range) {
                hipy_request_fallback();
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

        // str.replace(old, new): every non-overlapping occurrence, left to right, in one pass over
        // the original (so a `new` that contains `old` is not replaced again). An empty `old`
        // matches between all characters and at both ends, as in Python.
        inline std::string replace(std::string_view str, std::string_view oldVal, std::string_view newVal) {
            std::string output;
            if (oldVal.empty()) {
                output.reserve(str.size() + newVal.size() * (str.size() + 1));
                for (size_t i = 0; i < str.size();) {
                    output += newVal;
                    size_t start = i;
                    uint32_t cp;
                    utf8_next(str, i, cp);
                    output.append(str.substr(start, i - start));
                }
                output += newVal;
                return output;
            }
            output.reserve(str.size());
            size_t pos = 0;
            while (true) {
                size_t found = str.find(oldVal, pos);
                if (found == std::string_view::npos) {
                    output.append(str.substr(pos));
                    break;
                }
                output.append(str.substr(pos, found - pos));
                output += newVal;
                pos = found + oldVal.size();
            }
            return output;
        }

        // str.isdigit() for ASCII text: non-empty and every character one of 0-9.
        inline bool isdigit(std::string_view s) {
            if (s.empty()) return false;
            for (const char c : s) {
                if (c < '0' || c > '9') return false;
            }
            return true;
        }

        // ord(c): the code point of a one-character string (TypeError for any other length).
        inline int64_t ord(std::string_view s) {
            size_t i = 0;
            uint32_t cp = 0;
            if (s.empty() || !utf8_next(s, i, cp) || i != s.size()) {
                throw HipyError("ord() expected a character");
            }
            return cp;
        }

        // chr(i): the one-character string for a code point (ValueError outside range(0x110000)).
        // A surrogate (U+D800..U+DFFF) is a valid Python str that UTF-8 cannot hold: CPython's row.
        inline std::string chr(int64_t cp) {
            if (cp < 0 || cp > 0x10FFFF) throw HipyError("chr() arg not in range(0x110000)");
            std::string out;
            if (cp < 0x80) {
                out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                if (cp >= 0xD800 && cp <= 0xDFFF) hipy_request_fallback();
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            return out;
        }

        // repr(s) of a str, as Python writes it: single quotes unless the text has a ' and no ",
        // backslash escapes for \\ the quote \n \r \t, \xNN for the other ASCII control characters.
        // Characters outside ASCII are copied as they are, which is right for the printable ones;
        // code that must match CPython exactly calls require_ascii first.
        inline std::string repr(std::string_view s) {
            const bool has_single = s.find('\'') != std::string_view::npos;
            const bool has_double = s.find('"') != std::string_view::npos;
            const char quote = (has_single && !has_double) ? '"' : '\'';
            static const char hexdigits[] = "0123456789abcdef";
            std::string out;
            out.reserve(s.size() + 2);
            out.push_back(quote);
            for (const char ch : s) {
                const unsigned char c = static_cast<unsigned char>(ch);
                if (ch == quote || ch == '\\') { out.push_back('\\'); out.push_back(ch); }
                else if (ch == '\n') out += "\\n";
                else if (ch == '\r') out += "\\r";
                else if (ch == '\t') out += "\\t";
                else if (c < 0x20 || c == 0x7f) {
                    out += "\\x";
                    out.push_back(hexdigits[c >> 4]);
                    out.push_back(hexdigits[c & 0xF]);
                } else out.push_back(ch);
            }
            out.push_back(quote);
            return out;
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