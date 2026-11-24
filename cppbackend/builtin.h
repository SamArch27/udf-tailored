#ifndef BUILTIN_H
#define BUILTIN_H
#include "simdjson.h"
#include "builtin_commons.h"
#include "builtin_date.h"
#include "unicode_case.h"
#include <iostream>
#include <cstring>
#include <immintrin.h>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <fstream>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <random>
#include <mutex>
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

    // Python's whitespace (str.isspace(), what str.split() / strip() use) over UTF-8: the ASCII
    // set above plus U+0085, U+00A0, U+1680, U+2000..U+200A, U+2028, U+2029, U+202F, U+205F and
    // U+3000. space_at: the byte length of the whitespace character starting at s[i], else 0.
    // space_before: the same for the one ending at s[end-1].
    inline size_t space_at(std::string_view s, size_t i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) return (c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f)) ? 1 : 0;
        const size_t left = s.size() - i;
        if (c == 0xC2) return left >= 2 && (static_cast<unsigned char>(s[i + 1]) == 0x85 || static_cast<unsigned char>(s[i + 1]) == 0xA0) ? 2 : 0;
        if (c < 0xE1 || c > 0xE3 || left < 3) return 0;
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]), c2 = static_cast<unsigned char>(s[i + 2]);
        if (c == 0xE1) return c1 == 0x9A && c2 == 0x80 ? 3 : 0;                                    // U+1680
        if (c == 0xE3) return c1 == 0x80 && c2 == 0x80 ? 3 : 0;                                    // U+3000
        if (c1 == 0x80) return (c2 <= 0x8A || c2 == 0xA8 || c2 == 0xA9 || c2 == 0xAF) && c2 >= 0x80 ? 3 : 0;
        return c1 == 0x81 && c2 == 0x9F ? 3 : 0;                                                   // U+205F
    }

    inline size_t space_before(std::string_view s, size_t end) {
        const unsigned char c = static_cast<unsigned char>(s[end - 1]);
        if (c < 0x80) return space_at(s, end - 1);
        if (end >= 2 && static_cast<unsigned char>(s[end - 2]) == 0xC2) return space_at(s, end - 2);
        if (end >= 3) return space_at(s, end - 3) == 3 ? 3 : 0;
        return 0;
    }

    inline std::string_view ltrim(std::string_view str) {
        size_t i = 0, w;
        while (i < str.size() && (w = space_at(str, i)) != 0) i += w;
        str.remove_prefix(i);
        return str;
    }

    inline std::string_view rtrim(std::string_view str) {
        size_t end = str.size(), w;
        while (end > 0 && (w = space_before(str, end)) != 0) end -= w;
        return str.substr(0, end);
    }

    inline std::string_view trim(std::string_view str) {
        str = ltrim(str);
        str = rtrim(str);
        return str;
    }
}

// one character's membership in a generated regex class (hipy/regex_scanner.py): a 128-bit
// bitmap over ASCII, the only subjects a generated matcher sees
inline bool hipy_rx_in(const uint64_t* c, char ch) {
    const unsigned u = static_cast<unsigned char>(ch);
    return (c[u >> 6] >> (u & 63)) & 1;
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

    // Python's `random` module, exactly: CPython's Mersenne Twister (Modules/_randommodule.c:
    // init_genrand, init_by_array, genrand_uint32, random() as genrand_res53) and
    // Lib/random.py's gauss() with its cached second value. Seeded the same way (seed(n) for an
    // int n), the two give the same numbers in the same order, so a compiled random.gauss can
    // be checked against CPython's. One process-wide state, as Python's module-level functions
    // share one Random instance; a mutex keeps it consistent under DuckDB's threads (the order
    // in which rows draw is then the threads' order, as it is for Python's under the GIL).
    struct PyRandom {
        static constexpr int N = 624, M = 397;
        uint32_t mt[N];
        int index = N + 1;
        bool has_next = false;          // (gauss_next)
        double next = 0.0;

        void init_genrand(uint32_t s) {
            mt[0] = s;
            for (int i = 1; i < N; i++) mt[i] = 1812433253U * (mt[i - 1] ^ (mt[i - 1] >> 30)) + static_cast<uint32_t>(i);
            index = N;
        }
        void init_by_array(const uint32_t* key, size_t key_length) {
            init_genrand(19650218U);
            size_t i = 1, j = 0;
            for (size_t k = (N > key_length ? N : key_length); k; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525U)) + key[j] + static_cast<uint32_t>(j);
                i++; j++;
                if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
                if (j >= key_length) j = 0;
            }
            for (size_t k = N - 1; k; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
                i++;
                if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
            }
            mt[0] = 0x80000000U;
        }
        // random.seed(n) for an int n: the 32-bit words of |n|, least significant first
        void seed(int64_t n) {
            uint64_t u = n < 0 ? 0 - static_cast<uint64_t>(n) : static_cast<uint64_t>(n);
            uint32_t key[2];
            size_t len = 0;
            do { key[len++] = static_cast<uint32_t>(u & 0xffffffffU); u >>= 32; } while (u != 0);
            init_by_array(key, len);
            has_next = false;
        }
        uint32_t genrand_uint32() {
            static constexpr uint32_t mag01[2] = {0x0U, 0x9908b0dfU};
            uint32_t y;
            if (index >= N) {
                int kk;
                for (kk = 0; kk < N - M; kk++) {
                    y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
                    mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
                }
                for (; kk < N - 1; kk++) {
                    y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
                    mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
                }
                y = (mt[N - 1] & 0x80000000U) | (mt[0] & 0x7fffffffU);
                mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
                index = 0;
            }
            y = mt[index++];
            y ^= (y >> 11);
            y ^= (y << 7) & 0x9d2c5680U;
            y ^= (y << 15) & 0xefc60000U;
            y ^= (y >> 18);
            return y;
        }
        double random() {
            const uint32_t a = genrand_uint32() >> 5, b = genrand_uint32() >> 6;
            return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
        }
        double gauss(double mu, double sigma) {
            double z;
            if (has_next) {
                z = next;
                has_next = false;
            } else {
                const double x2pi = random() * (2.0 * 3.141592653589793);
                const double g2rad = std::sqrt(-2.0 * std::log(1.0 - random()));
                z = std::cos(x2pi) * g2rad;
                next = std::sin(x2pi) * g2rad;
                has_next = true;
            }
            return mu + z * sigma;
        }
    };
    struct PyRandomShared {
        std::mutex lock;
        PyRandom r;
        PyRandomShared() {
            // (unseeded, Python takes its seed from the OS: so does this)
            std::random_device dev;
            uint32_t key[4] = {dev(), dev(), dev(), dev()};
            r.init_by_array(key, 4);
        }
    };
    inline PyRandomShared& hipy_py_random() { static PyRandomShared s; return s; }

    // random.seed(n) (the extension's hipy_random_seed(n): what a run calls next to Python's own)
    inline void random_seed(int64_t n) {
        auto& s = hipy_py_random();
        std::lock_guard<std::mutex> g(s.lock);
        s.r.seed(n);
    }

    inline double random_gauss(double mu, double sigma) {
        auto& s = hipy_py_random();
        std::lock_guard<std::mutex> g(s.lock);
        return s.r.gauss(mu, sigma);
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

    // True when Python's json.loads certainly rejects `s` too (it raises JSONDecodeError). Called
    // only for text simdjson refused; decides it with the grammar Python's json module accepts --
    // JSON plus NaN, Infinity and -Infinity, any \uXXXX escape (lone surrogates included), any
    // integer length -- so that text simdjson refuses only for those reasons (or for its own
    // limits) stays undecided (CPython's row), and everything else is an error the UDF's own
    // except clause answers. Also certainly invalid: a leading byte-order mark ("Unexpected
    // UTF-8 BOM"). Nesting deeper than hipy_json_max_depth is left undecided (Python may give
    // up with RecursionError before it reaches the error).
    inline bool json_certainly_invalid(std::string_view s) {
        if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF && static_cast<unsigned char>(s[1]) == 0xBB
            && static_cast<unsigned char>(s[2]) == 0xBF) return true;
        const size_t n = s.size();
        size_t i = 0;
        auto ws = [&] { while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; };
        auto digit = [&](size_t k) { return k < n && s[k] >= '0' && s[k] <= '9'; };
        auto hex = [&](size_t k) {
            if (k >= n) return false;
            const char c = s[k];
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        };
        auto word = [&](std::string_view w) {
            if (s.substr(i, w.size()) != w) return false;
            i += w.size();
            return true;
        };
        // a string starting at s[i] == '"'
        auto string = [&] {
            ++i;
            while (i < n) {
                const unsigned char c = static_cast<unsigned char>(s[i]);
                if (c == '"') { ++i; return true; }
                if (c < 0x20) return false;                         // (strict=True)
                if (c == '\\') {
                    if (i + 1 >= n) return false;
                    const char e = s[i + 1];
                    if (e == 'u') {
                        if (!(hex(i + 2) && hex(i + 3) && hex(i + 4) && hex(i + 5))) return false;
                        i += 6;
                    } else if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                        i += 2;
                    } else {
                        return false;
                    }
                    continue;
                }
                ++i;
            }
            return false;                                           // unterminated
        };
        // a scalar value starting at s[i] (not '[' / '{')
        auto scalar = [&] {
            if (i >= n) return false;
            const char c = s[i];
            if (c == '"') return string();
            if (c == '-' || digit(i)) {
                if (s.substr(i).starts_with("-Infinity")) { i += 9; return true; }
                size_t j = i + (c == '-');
                if (!digit(j)) return false;
                if (s[j] == '0') ++j; else while (digit(j)) ++j;
                if (j < n && s[j] == '.' && digit(j + 1)) { j += 2; while (digit(j)) ++j; }
                if (j < n && (s[j] == 'e' || s[j] == 'E')) {
                    size_t k = j + 1 + (j + 1 < n && (s[j + 1] == '+' || s[j + 1] == '-'));
                    if (digit(k)) { j = k + 1; while (digit(j)) ++j; }
                }
                i = j;
                return true;
            }
            return word("true") || word("false") || word("null") || word("NaN") || word("Infinity");
        };
        // iterative: `stack` holds the open containers ('[' or '{')
        std::string stack;
        ws();
        for (;;) {
            // expecting a value
            if (i >= n) return true;
            if (s[i] == '[' || s[i] == '{') {
                const char open = s[i++];
                if (stack.size() >= hipy_json_max_depth) return false;
                stack.push_back(open);
                ws();
                if (i < n && s[i] == (open == '[' ? ']' : '}')) { ++i; stack.pop_back(); }
                else if (open == '{') {
                    if (i >= n || s[i] != '"' || !string()) return true;
                    ws();
                    if (i >= n || s[i] != ':') return true;
                    ++i; ws();
                    continue;                                       // the member's value
                } else {
                    continue;                                       // the first element
                }
            } else if (!scalar()) {
                return true;
            }
            // after a value: close containers, or a comma and the next element / member
            for (;;) {
                ws();
                if (stack.empty()) return i < n;                    // "Extra data"
                const char open = stack.back();
                if (i < n && s[i] == (open == '[' ? ']' : '}')) { ++i; stack.pop_back(); continue; }
                if (i >= n || s[i] != ',') return true;
                ++i; ws();
                if (open == '{') {
                    if (i >= n || s[i] != '"' || !string()) return true;
                    ws();
                    if (i >= n || s[i] != ':') return true;
                    ++i; ws();
                }
                break;                                              // expecting the value
            }
        }
    }

    // Parse `s` with the call site's parser. `root_is_list`: the speculated root type.
    //
    // A text simdjson refuses goes to CPython, which is then right by definition (Python's
    // json accepts some things simdjson does not: NaN, Infinity, lone surrogates). The other
    // direction needs care: what simdjson accepts must mean the same to Python. Two cases are
    // known and handled here -- a leading byte-order mark (simdjson skips it, Python refuses
    // it) and the nesting depth above; test/differential fuzzes for more.
    // The non-throwing core: false for text that is certainly not JSON (the caller raises, or
    // inside a try body flags it failed); otherwise true with `out` set (a null handle and a
    // fallback request for text only CPython can settle).
    // The JSON row cache: the documents parsed in the current row (hipy_row_epoch), each in a
    // parser of its own, so that the calls of one row that parse the same text -- the typed bodies
    // compile_typed_multi tries in turn, one per predicted type -- share one parse: a row whose
    // JSON fits none of the predicted types costs one parse and a root check per type before
    // CPython, not one parse per type. Keyed by the text's buffer and length within the row (the
    // wrapper's argument, the same buffer for every body); at most four texts a row, past that a
    // call parses on its own. Off outside the DuckDB wrapper's row loop (epoch 0).
    struct JsonRowCacheSlot {
        uint64_t epoch = 0;
        const char* data = nullptr;
        size_t size = 0;
        int status = 0;                 // 1 a document, 2 for CPython, 3 certainly not JSON
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
    };
    // A call site's own JSON parser, per thread. Sites are many (every UDF and variant of an
    // extension), so they are not one initial-exec pointer each -- the static TLS a dlopen'ed
    // library may use is small -- but slots of one per-thread table, found by a per-site index.
    struct SiteParsers { std::vector<std::unique_ptr<simdjson::dom::parser>> v; };
    inline size_t hipy_next_site_id() { static std::atomic<size_t> n{0}; return n.fetch_add(1); }
    template <class Tag>
    inline simdjson::dom::parser& hipy_site_parser() {
        static const size_t id = hipy_next_site_id();
        auto& v = hipy_tls<SiteParsers>().v;
        if (__builtin_expect(id >= v.size() || !v[id], 0)) {
            if (id >= v.size()) v.resize(id + 1);
            v[id] = std::make_unique<simdjson::dom::parser>();
        }
        return *v[id];
    }

    struct JsonRowCache { JsonRowCacheSlot slot[4]; };
    inline JsonRowCacheSlot (&hipy_json_row_cache())[4] { return hipy_tls<JsonRowCache>().slot; }

    // The row's slot for `s` (`fresh`: just claimed, not parsed yet), or nullptr (no cache).
    inline JsonRowCacheSlot* json_row_cache_slot(const std::string& s, bool& fresh) {
        const uint64_t ep = hipy_row_epoch;
        if (ep == 0) return nullptr;
        for (auto& c : hipy_json_row_cache())
            if (c.epoch == ep && c.data == s.data() && c.size == s.size()) { fresh = false; return &c; }
        for (auto& c : hipy_json_row_cache())
            if (c.epoch != ep) { c.epoch = ep; c.data = s.data(); c.size = s.size(); c.status = 0; fresh = true; return &c; }
        return nullptr;
    }

    // Parses `s` (status as JsonRowCacheSlot's), through the row cache when there is one.
    inline int json_parse_row(simdjson::dom::parser& own, const std::string& s, simdjson::dom::element& doc) {
        bool fresh = true;
        JsonRowCacheSlot* c = json_row_cache_slot(s, fresh);
        if (c != nullptr && !fresh) { doc = c->doc; return c->status; }
        simdjson::dom::parser& parser = c != nullptr ? c->parser : own;
        bool bom = s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF && static_cast<unsigned char>(s[1]) == 0xBB
                   && static_cast<unsigned char>(s[2]) == 0xBF;
        if (!bom && parser.max_depth() != hipy_json_max_depth) {
            bom = parser.allocate(std::max<size_t>(s.size(), 64), hipy_json_max_depth) != simdjson::SUCCESS;   // (once per parser)
        }
        int status = 1;
        if (bom || parser.parse(s).get(doc)) status = json_certainly_invalid(s) ? 3 : 2;
        if (c != nullptr) { c->doc = doc; c->status = status; }
        return status;
    }

    // The document the current row parsed from `s` (the same buffer and length), or nullptr: what
    // the DuckDB wrapper hands to the CPython fallback (hipy_json_py.h), so that a row the typed
    // code gave up on is not parsed a second time by the UDF's own json.loads. `s` is one of the
    // wrapper's argument buffers, alive for the whole row, so a slot of this row with the same
    // address and length was parsed from it: no copy of the text is kept to compare against.
    // (A document parsed from a copy of the argument is not found; CPython then parses the row.)
    inline const simdjson::dom::element* json_row_cache_doc(std::string_view s) {
        const uint64_t ep = hipy_row_epoch;
        if (ep == 0) return nullptr;
        for (auto& c : hipy_json_row_cache())
            if (c.epoch == ep && c.status == 1 && c.data == s.data() && c.size == s.size())
                return &c.doc;
        return nullptr;
    }

    inline bool json_loads_handle_try(simdjson::dom::parser& parser, const std::string& s, bool root_is_list,
                                      simdjson::dom::element& out) {
        simdjson::dom::element doc;
        const int status = json_parse_row(parser, s, doc);
        if (status != 1) {
            // Text no JSON parser accepts -- Python's included -- raises here, as json.loads does,
            // so the UDF's own except clause answers it; only text Python might still accept goes
            // to CPython.
            if (status == 3) return false;
            hipy_request_fallback();
            out = json_null_element();
            return true;
        }
        if ((root_is_list ? !doc.is_array() : !doc.is_object()) || hipy_forced_miss()) {
            hipy_request_fallback();
        }
        out = doc;
        return true;
    }

    // Outside a try body: the same, raising for certainly-invalid text as json.loads does.
    inline simdjson::dom::element json_loads_handle(simdjson::dom::parser& parser, const std::string& s, bool root_is_list) {
        simdjson::dom::element out;
        if (!json_loads_handle_try(parser, s, root_is_list, out)) throw HipyError("Expecting value: line 1 column 1 (char 0)");
        return out;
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
        // Only text Python's json.loads certainly rejects is an error here (see
        // json_certainly_invalid; simdjson also skips a byte-order mark Python refuses). Text it
        // might accept, and JSON that is not a list of strings -- which Python returns as is --
        // is a row for CPython (the fallback flag; in a UDF without a fallback the error stands).
        struct ParserTag {};
        simdjson::dom::parser& parser = hipy_site_parser<ParserTag>();
        simdjson::dom::element doc;
        if (const int status = json_parse_row(parser, s, doc); status != 1) {
            if (status == 2) hipy_request_fallback();
            return "json.loads: malformed JSON";
        }
        simdjson::dom::array arr;
        if (doc.get_array().get(arr) || hipy_forced_miss()) {
            hipy_request_fallback();
            return "json.loads: expected a JSON array, got a different JSON type";
        }
        result.reserve(arr.size());
        for (auto element : arr) {
            std::string_view sv;
            if (element.get_string().get(sv)) {
                hipy_request_fallback();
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
        // runs of characters JSON copies as is (printable ASCII but '"' and '\\') are appended
        // whole; the end of a run is found 64 bytes at a time with AVX-512
        auto plain = [](unsigned char c) { return c >= 0x20 && c <= 0x7E && c != '"' && c != '\\'; };
        for (size_t i = 0; i < s.size();) {
            size_t j = i;
#if defined(__AVX512BW__)
            const __m512i lo = _mm512_set1_epi8(0x1F), quote = _mm512_set1_epi8('"'), bs = _mm512_set1_epi8('\\');
            while (j + 64 <= s.size()) {
                const __m512i v = _mm512_loadu_si512(s.data() + j);
                // special: <= 0x1F or >= 0x7F (signed compare: bytes >= 0x80 are negative), '"' or '\\'
                __mmask64 m = _mm512_cmple_epi8_mask(v, lo) | _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(0x7F))
                              | _mm512_cmpeq_epi8_mask(v, quote) | _mm512_cmpeq_epi8_mask(v, bs);
                if (m) { j += static_cast<size_t>(__builtin_ctzll(m)); goto found; }
                j += 64;
            }
#endif
            while (j < s.size() && plain(static_cast<unsigned char>(s[j]))) j++;
#if defined(__AVX512BW__)
        found:
#endif
            if (j > i) { out.append(s.data() + i, j - i); i = j; continue; }
            const unsigned char c = static_cast<unsigned char>(s[i]);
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

    // The shape guard (hipy/lib/shaped.py) for a shape of at most 16 positions, each a byte range:
    // s has exactly n bytes and s[i] - lo[i] <= span[i] (unsigned) for every i. One masked load of
    // the n bytes and one compare of all 16 lanes (lanes past n: span 255, always true).
    inline bool shape_ranges16(std::string_view s, size_t n, const uint8_t* lo, const uint8_t* span) {
        if (s.size() != n) return false;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m128i v = _mm_maskz_loadu_epi8(static_cast<__mmask16>((1u << n) - 1u), s.data());
        const __m128i d = _mm_sub_epi8(v, _mm_load_si128(reinterpret_cast<const __m128i*>(lo)));
        return _mm_cmple_epu8_mask(d, _mm_load_si128(reinterpret_cast<const __m128i*>(span))) == 0xFFFFu;
#else
        for (size_t i = 0; i < n; i++)
            if (static_cast<uint8_t>(static_cast<uint8_t>(s[i]) - lo[i]) > span[i]) return false;
        return true;
#endif
    }

    // The same guard for a whole chunk of rows, 4 at a time, over DuckDB's strings as they are
    // stored (duckdb::string_t, 16 bytes: a 4-byte length, then the bytes inline if there are at
    // most 12 of them). `lo16`/`span16` cover all 16 bytes of one string_t -- the length (lanes
    // 0-3: exactly n), the shape's ranges (lanes 4..4+n-1) and don't-care lanes (span 255) -- so
    // one 64-byte load (4 strings, when the rows are consecutive; else 4 16-byte loads into one
    // register), one subtract and one compare check 4 rows, length included. Only for n <= 12: a
    // longer string keeps only a 4-byte prefix inline. A string of another length fails at its
    // length lanes, whatever the rest of its 16 bytes holds (a pointer, for a long string).
    // `at(r)`: the address of row r's string_t; ok[r] = 1 iff row r has the shape.
    template <bool Consecutive, class At>
    inline void shape_rows16(size_t count, At at, const uint8_t* lo16, const uint8_t* span16, uint8_t* ok) {
        size_t r = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m128i lo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo16));
        const __m128i span1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(span16));
        const __m512i lo = _mm512_broadcast_i32x4(lo1), span = _mm512_broadcast_i32x4(span1);
        for (; r + 4 <= count; r += 4) {
            __m512i v;
            if constexpr (Consecutive) {
                v = _mm512_loadu_si512(at(r));
            } else {
                v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at(r))));
                v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(at(r + 1))), 1);
                v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(at(r + 2))), 2);
                v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(at(r + 3))), 3);
            }
            const uint64_t m = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, lo), span);
            ok[r] = static_cast<uint16_t>(m) == 0xFFFFu;
            ok[r + 1] = static_cast<uint16_t>(m >> 16) == 0xFFFFu;
            ok[r + 2] = static_cast<uint16_t>(m >> 32) == 0xFFFFu;
            ok[r + 3] = static_cast<uint16_t>(m >> 48) == 0xFFFFu;
        }
#endif
        for (; r < count; r++) {        // (the last rows of the chunk, or no AVX-512)
            const uint8_t* p = reinterpret_cast<const uint8_t*>(at(r));
            bool good = true;
            for (size_t i = 0; i < 16; i++)
                good &= static_cast<uint8_t>(p[i] - lo16[i]) <= span16[i];
            ok[r] = good;
        }
    }

    // prefix + sep.join(json.dumps(e) for e in v) (hipy/opt/peepholes.py's _fuse_join_loops: the
    // loop json.dumps(list[str]) is traced to): every element escaped onto one buffer, reserved
    // for the unescaped size plus quotes.
    template <class Vec>
    inline std::string json_join_list(std::string_view prefix, std::string_view sep, const Vec& v) {
        size_t n = prefix.size() + 2;
        for (const auto& e : v) n += std::string_view(e).size() + 2 + sep.size();
        std::string out = pooled_string(n);
        out.append(prefix);
        bool first = true;
        for (const auto& e : v) {
            if (!first) out.append(sep);
            first = false;
            json_escape_string_into(out, std::string_view(e));
        }
        return out;
    }

    // Every element quoted and escaped as json.dumps writes it, once (hipy/opt/stream_producers.py's
    // hoist_json_escapes: combinations' pairs joined from these instead of escaping each name per pair).
    // The escaped strings live in a recycling_strings (a function-local list): their buffers come
    // from hipy_string_pool and go back to it when the list dies, so a warm thread allocates none.
    struct recycling_strings : std::vector<std::string> {
        ~recycling_strings() {
            auto& pool = hipy_string_pool();
            for (auto& s : *this)
                if (s.capacity() > 15 && pool.size() < 1024) pool.push_back(std::move(s));
        }
    };
    template <class Vec>
    inline void json_escape_each_into(std::vector<std::string>& out, const Vec& v) {
        auto& pool = hipy_string_pool();
        out.reserve(v.size());
        for (const auto& e : v) {
            const std::string_view s(e);
            std::string q;
            if (!pool.empty()) { q = std::move(pool.back()); pool.pop_back(); q.clear(); }
            q.reserve(s.size() + 2);
            json_escape_string_into(q, s);
            out.push_back(std::move(q));
        }
    }
    template <class Vec>
    inline builtin::ref_ptr<std::vector<std::string>> json_escape_each(const Vec& v) {
        auto out = builtin::make_ref<std::vector<std::string>>();
        json_escape_each_into(*out, v);
        return out;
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
            size_t i = 0;
#if defined(__AVX512BW__)
            for (; i + 64 <= s.size(); i += 64)
                if (_mm512_movepi8_mask(_mm512_loadu_si512(s.data() + i))) return false;
#endif
            for (; i < s.size(); ++i)
                if (static_cast<unsigned char>(s[i]) >= 0x80) return false;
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
            size_t i = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            // a character starts at every byte that is not a continuation byte (0x80..0xBF, as
            // signed bytes -128..-65). Up to 32 bytes (most UDF arguments: a date, a word, a
            // code) by one masked 128/256-bit load: zmm registers in a short per-row call can lower
            // the core's clock for the code around it (cleandate: ~10% slower with them)
            if (s.size() <= 16) {
                const __mmask16 m = static_cast<__mmask16>(_bzhi_u32(0xFFFFu, static_cast<unsigned>(s.size())));
                return __builtin_popcount(_mm_mask_cmpgt_epi8_mask(m, _mm_maskz_loadu_epi8(m, s.data()), _mm_set1_epi8(-65)));
            }
            if (s.size() <= 32) {
                const __mmask32 m = _bzhi_u32(~0u, static_cast<unsigned>(s.size()));
                return __builtin_popcount(_mm256_mask_cmpgt_epi8_mask(m, _mm256_maskz_loadu_epi8(m, s.data()), _mm256_set1_epi8(-65)));
            }
            // longer: 64 bytes at a time, the tail by one masked load
            const __m512i cont_max = _mm512_set1_epi8(-65);
            for (; i + 64 <= s.size(); i += 64)
                n += __builtin_popcountll(_mm512_cmpgt_epi8_mask(_mm512_loadu_si512(s.data() + i), cont_max));
            if (i < s.size()) {
                const __mmask64 m = _bzhi_u64(~0ULL, static_cast<unsigned>(s.size() - i));
                n += __builtin_popcountll(_mm512_mask_cmpgt_epi8_mask(m, _mm512_maskz_loadu_epi8(m, s.data() + i), cont_max));
            }
            return n;
#endif
            for (; i < s.size(); ++i) n += (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80;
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

        template <class Str>        // (std::string, or std::string_view: hipy/opt/list_views.py)
        inline void split_into(std::vector<Str>& result, std::string_view s, std::string_view pattern, int64_t maxsplit) {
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
            size_t w;
            while (pos < n) {
                while (pos < n && (w = space_at(s, pos)) != 0) pos += w;
                if (pos >= n) break;
                if (maxsplit >= 0 && count >= maxsplit) {
                    f(s.substr(pos));
                    return;
                }
                size_t start = pos;
                while (pos < n && space_at(s, pos) == 0) pos++;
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

        template <class Str>
        inline void split_whitespace_into(std::vector<Str>& result, std::string_view s, int64_t maxsplit) {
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
        // ---- indexing by character, for any text -------------------------------------------
        // In a UDF compiled with a CPython fallback, s[i] and s[a:b] count characters (code
        // points), as Python does, rather than bytes (hipy/lib/builtins.py's str.__getitem__,
        // attribute "cp" on scalar.string.at / substr / at_eq). An ASCII prefix is a byte count.

        // Byte offset of character n (n >= 0) of UTF-8 `s`: s.size() if s has exactly n
        // characters, SIZE_MAX if fewer.
        inline size_t char_offset(std::string_view s, int64_t n) {
            if (n <= 0) return 0;
            const size_t want = static_cast<size_t>(n);
            const size_t lim = std::min(s.size(), want);
            size_t i = 0;
            while (i < lim && static_cast<unsigned char>(s[i]) < 0x80) ++i;
            if (i == want) return i;
            size_t k = i;
            while (i < s.size() && k < want) {
                const unsigned char c = static_cast<unsigned char>(s[i]);
                i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
                ++k;
            }
            return k == want ? std::min(i, s.size()) : SIZE_MAX;
        }

        inline size_t char_bytes_at(std::string_view s, size_t b) {
            const unsigned char c = static_cast<unsigned char>(s[b]);
            return std::min<size_t>(c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4, s.size() - b);
        }

        inline std::string at_cp(std::string_view s, int64_t pos) {
            const size_t b = pos < 0 ? SIZE_MAX : char_offset(s, pos);
            if (b >= s.size()) throw HipyError("string index out of range");
            return std::string(s.substr(b, char_bytes_at(s, b)));
        }

        // start <= end, both within [0, number of characters] (the caller normalizes them).
        inline std::string_view substr_cp_view(std::string_view s, int64_t start, int64_t end) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            // a short all-ASCII string (one masked load tells): character offsets are byte offsets.
            // (a 256-bit load: no zmm register in a short per-row call, see char_length)
            if (s.size() <= 32) {
                const __mmask32 m = _bzhi_u32(~0u, static_cast<unsigned>(s.size()));
                if (_mm256_movepi8_mask(_mm256_maskz_loadu_epi8(m, s.data())) == 0) {
                    const size_t b0 = std::min(static_cast<size_t>(start), s.size());
                    const size_t b1 = std::min(static_cast<size_t>(end), s.size());
                    return s.substr(b0, b1 > b0 ? b1 - b0 : 0);
                }
            }
#endif
            const size_t b0 = std::min(char_offset(s, start), s.size());
            const size_t b1 = std::min(char_offset(s, end), s.size());
            return s.substr(b0, b1 > b0 ? b1 - b0 : 0);
        }

        inline std::string substr_cp(std::string_view s, int64_t start, int64_t end) {
            return std::string(substr_cp_view(s, start, end));
        }

        // ASCII matcher generated for one pattern (hipy/regex_scanner.py): Python's leftmost match
        // at or after `start` (exactly at it if `anchored`) of an all-ASCII subject; ov[0..1] the
        // match, ov[2..3] group 1 (SIZE_MAX when it did not take part).
        using RegexScanner = bool (*)(const char* s, size_t n, size_t start, bool anchored, size_t* ov);

        class CompiledPattern {
        public:
            // With a scanner (a pattern hipy/regex_scanner.py compiles), an ASCII subject is
            // matched by it and only other subjects by PCRE2. `nonempty`: the pattern cannot
            // match the empty string -- findall and sub use the scanner only then (their rules
            // for empty matches are left to PCRE2).
            CompiledPattern(const char* pattern, RegexScanner scanner, bool nonempty)
                : CompiledPattern(pattern) { scanner_ = scanner; nonempty_ = nonempty; }
            // the pattern has a group 1 (so findall returns it, '' when it did not take part)
            bool has_group() const {
                uint32_t groups = 0;
                pcre2_pattern_info(code_, PCRE2_INFO_CAPTURECOUNT, &groups);
                return groups > 0;
            }
            RegexScanner scanner() const { return scanner_; }
            RegexScanner scanner_nonempty() const { return nonempty_ ? scanner_ : nullptr; }
            explicit CompiledPattern(const char* pattern) {
                int errornumber;
                PCRE2_SIZE erroroffset;
                // Python's str patterns are Unicode: \w, \d, \s and case-insensitivity cover every
                // script, and . or [^...] match one character, not one byte. PCRE2_UTF makes the
                // subject a sequence of code points, PCRE2_UCP gives \w/\d/\s their Unicode
                // classes (\w = \p{L}\p{N}_, which is Python's isalnum() or '_').
                code_ = pcre2_compile((PCRE2_SPTR) pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP,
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
            RegexScanner scanner_ = nullptr;
            bool nonempty_ = false;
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

        namespace detail {
            // One match-data block per thread for the single-shot matches below (test, match):
            // they read the ovector right after pcre2_match and call nothing in between, so
            // reusing it is safe, and it saves an allocation and a free per call. 16 pairs covers
            // every pattern with up to 15 groups; a pattern with more gets its own block.
            struct ScopedMatchData {
                pcre2_match_data* md;
                bool owned;
                explicit ScopedMatchData(const pcre2_code* code) {
                    HIPY_TLS_IE static thread_local pcre2_match_data* shared = nullptr;
                    if (__builtin_expect(shared == nullptr, 0)) shared = pcre2_match_data_create(16, nullptr);
                    uint32_t groups = 0;
                    pcre2_pattern_info(code, PCRE2_INFO_CAPTURECOUNT, &groups);
                    owned = groups + 1 > 16;
                    md = owned ? pcre2_match_data_create_from_pattern(code, nullptr) : shared;
                }
                ~ScopedMatchData() { if (owned) pcre2_match_data_free(md); }
                ScopedMatchData(const ScopedMatchData&) = delete;
                ScopedMatchData& operator=(const ScopedMatchData&) = delete;
            };

            // Number of characters in UTF-8 s[0, b).
            inline int64_t char_count(std::string_view s, size_t b) {
                int64_t n = 0;
                for (size_t i = 0; i < b && i < s.size(); ++i) n += (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80;
                return n;
            }
        }

        inline bool re_test(std::string_view s, const CompiledPattern& pat) {
            if (pat.scanner() && is_ascii(s)) {
                size_t ov[4];
                return pat.scanner()(s.data(), s.size(), 0, false, ov);
            }
            detail::ScopedMatchData md(pat.code());
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), 0, 0, md.md, nullptr);
            return rc > 0;
        }

        // `pos` and the result are byte offsets, or -- with `chars` (code compiled with a
        // fallback, where str indexing counts characters) -- character offsets, as in Python.
        inline int64_t re_match_group1_start(std::string_view s, int64_t pos, const CompiledPattern& pat,
                                             bool chars = false) {
            if (pos < 0) return -1;
            size_t b = chars ? char_offset(s, pos) : static_cast<size_t>(pos);
            if (b > s.size()) return -1;
            if (pat.scanner() && is_ascii(s)) {         // (characters are bytes)
                size_t ov[4];
                if (!pat.scanner()(s.data(), s.size(), b, true, ov) || ov[2] == SIZE_MAX) return -1;
                return static_cast<int64_t>(ov[2]);
            }
            detail::ScopedMatchData md(pat.code());
            // PCRE2_ANCHORED forces the match to begin exactly at `pos`,
            // matching Python's Pattern.match(text, pos) semantics (as
            // opposed to search(), which tries every later position too).
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), (PCRE2_SIZE) b,
                                 PCRE2_ANCHORED, md.md, nullptr);
            int64_t result = -1;
            if (rc > 0) {
                if (auto span = detail::group1_span(md.md)) {
                    result = chars ? detail::char_count(s, span->first) : (int64_t) span->first;
                }
                // else: matched, but the pattern has no group 1 (or it
                // didn't participate) -- same -1 as the old std::regex
                // version returned in that case.
            }
            return result;
        }

        // Pattern.match(s, pos) for a match object of which only truthiness and start(1) are read
        // (hipy/lib/re.py's Match): -2 for no match, else the start of group 1 (-1 when the
        // group did not take part, as Match.start(1) says). Offsets in characters if `chars`.
        inline int64_t re_match_group1(std::string_view s, int64_t pos, const CompiledPattern& pat, bool chars = false) {
            if (pos < 0) pos = 0;                         // (Python clamps a negative pos to 0)
            size_t b = chars ? char_offset(s, pos) : static_cast<size_t>(pos);
            if (b > s.size()) return -2;
            if (pat.scanner() && is_ascii(s)) {
                size_t ov[4];
                if (!pat.scanner()(s.data(), s.size(), b, true, ov)) return -2;
                return ov[2] == SIZE_MAX ? -1 : static_cast<int64_t>(ov[2]);
            }
            detail::ScopedMatchData md(pat.code());
            int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), (PCRE2_SIZE) b,
                                 PCRE2_ANCHORED, md.md, nullptr);
            if (rc <= 0) return -2;
            if (auto span = detail::group1_span(md.md)) {
                return chars ? detail::char_count(s, span->first) : (int64_t) span->first;
            }
            return -1;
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
            if (pat.scanner_nonempty() && is_ascii(s)) {
                // every match non-empty: Python's sub is the plain left-to-right replacement;
                // `repl` is in PCRE2's syntax ($1, ${1}, $$, see the cppbackend translation)
                std::string out;
                out.reserve(s.size());
                size_t ov[4], i = 0;
                while (i <= s.size() && pat.scanner_nonempty()(s.data(), s.size(), i, false, ov)) {
                    out.append(s.data() + i, ov[0] - i);
                    for (size_t k = 0; k < repl.size(); ++k) {
                        if (repl[k] != '$' || k + 1 == repl.size()) { out.push_back(repl[k]); continue; }
                        if (repl[k + 1] == '$') { out.push_back('$'); ++k; continue; }
                        size_t j = k + 1;
                        bool brace = repl[j] == '{';
                        if (brace) ++j;
                        size_t g = 0, d = j;
                        while (d < repl.size() && repl[d] >= '0' && repl[d] <= '9') g = g * 10 + (repl[d++] - '0');
                        if (d == j || (brace && (d == repl.size() || repl[d] != '}')) || g > 1)
                            goto pcre;                      // (anything else: PCRE2's own rules)
                        if (g == 0) out.append(s.data() + ov[0], ov[1] - ov[0]);
                        else if (ov[2] != SIZE_MAX) out.append(s.data() + ov[2], ov[3] - ov[2]);
                        k = brace ? d : d - 1;
                    }
                    i = ov[1];
                }
                out.append(s.data() + i, s.size() - i);
                return out;
            }
        pcre:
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
            if (pat.scanner_nonempty() && is_ascii(s)) {
                // every match non-empty, so the next search starts where the last match ended
                size_t ov[4], i = 0;
                const bool group = pat.has_group();
                while (i <= s.size() && pat.scanner_nonempty()(s.data(), s.size(), i, false, ov)) {
                    const bool go_on = !group ? f(s.substr(ov[0], ov[1] - ov[0]))
                                     : ov[2] != SIZE_MAX ? f(s.substr(ov[2], ov[3] - ov[2])) : f(std::string_view());
                    if (!go_on) return;
                    i = ov[1];
                }
                return;
            }
            std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> md(
                pcre2_match_data_create_from_pattern(pat.code(), nullptr), &pcre2_match_data_free);
            pcre2_match_data* match_data = md.get();
            PCRE2_SIZE offset = 0;
            uint32_t check = 0;     // the subject's UTF-8 is checked by the first call only: checking
                                    // it on every call would make a findall quadratic
            while (offset <= s.size()) {
                int rc = pcre2_match(pat.code(), (PCRE2_SPTR) s.data(), s.size(), offset, check, match_data, nullptr);
                check = PCRE2_NO_UTF_CHECK;
                if (rc <= 0) break;
                PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);
                PCRE2_SIZE match_start = ovector[0], match_end = ovector[1];
                bool go_on;
                if (auto span = detail::group1_span(match_data)) {
                    go_on = f(s.substr(span->first, span->second - span->first));
                } else if (pcre2_get_ovector_count(match_data) > 1 && pat.has_group()) {
                    go_on = f(std::string_view());          // (group 1 did not take part: '' in Python)
                } else {
                    go_on = f(s.substr(match_start, match_end - match_start));
                }
                if (!go_on) break;
                // after an empty match, step over one character (not one byte: never into the
                // middle of one)
                offset = (match_end == offset) ? match_end + (match_end < s.size() ? char_bytes_at(s, match_end) : 1)
                                               : match_end;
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

        // str.lower() / str.upper() for any text, with CPython's own mappings (unicode_case.h,
        // generated from the CPython that answers fallback rows): one character can map to
        // several (upper('ß') == 'SS'). ASCII runs take the byte loop. The one context-dependent
        // rule, lower()'s final sigma (U+03A3 becomes U+03C2 at the end of a word), needs Unicode's
        // "cased" and "case-ignorable" properties, also generated from CPython (final_sigma below).
        template <size_t N>
        inline bool in_ranges(const uint32_t (&r)[N], uint32_t cp) {
            // r holds [first, last] pairs, sorted: the last pair whose first <= cp
            size_t lo = 0, hi = N / 2;
            while (lo < hi) { size_t mid = (lo + hi) / 2; if (r[2 * mid] <= cp) lo = mid + 1; else hi = mid; }
            return lo > 0 && cp <= r[2 * (lo - 1) + 1];
        }

        // CPython's final-sigma context (unicodeobject.c, handle_capital_sigma): skipping
        // case-ignorable characters, a cased character precedes the sigma at s[b, e) and none
        // follows it.
        inline bool final_sigma(std::string_view s, size_t b, size_t e) {
            auto ignorable = [](uint32_t cp) { return in_ranges(unicode_case::case_ignorable, cp); };
            auto cased = [](uint32_t cp) { return in_ranges(unicode_case::cased, cp); };
            bool before = false;
            size_t j = b;
            while (j > 0) {
                size_t k = j - 1;
                while (k > 0 && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80) --k;
                size_t t = k;
                uint32_t cp;
                if (!utf8_next(s, t, cp)) return false;
                if (ignorable(cp)) { j = k; continue; }
                before = cased(cp);
                break;
            }
            if (!before) return false;
            size_t i = e;
            while (i < s.size()) {
                uint32_t cp;
                if (!utf8_next(s, i, cp)) return true;
                if (ignorable(cp)) continue;
                return !cased(cp);
            }
            return true;
        }

        template <size_t N>
        inline void case_map_into(std::string& out, std::string_view s, const uint32_t (&cps)[N],
                                  const uint32_t (&at)[N], const char* pool, bool to_lower) {
            // ASCII fast path: the ASCII prefix (usually all of `s`) is mapped straight into the
            // output buffer, 64 bytes at a time with AVX-512, the rest char by char below
            size_t i = 0;
            {
                const size_t base = out.size();
                out.resize(base + s.size());
                char* o = out.data() + base;
                const unsigned char lo = to_lower ? 'A' : 'a';
#if defined(__AVX512BW__)
                const __m512i vlo = _mm512_set1_epi8(static_cast<char>(lo)), v26 = _mm512_set1_epi8(26),
                              v32 = _mm512_set1_epi8(32);
                while (i + 64 <= s.size()) {
                    const __m512i v = _mm512_loadu_si512(s.data() + i);
                    if (_mm512_movepi8_mask(v)) break;          // a non-ASCII byte in this block
                    const __mmask64 letter = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vlo), v26);
                    const __m512i r = to_lower ? _mm512_mask_add_epi8(v, letter, v, v32)
                                               : _mm512_mask_sub_epi8(v, letter, v, v32);
                    _mm512_storeu_si512(o + i, r);
                    i += 64;
                }
#endif
                while (i < s.size()) {
                    const unsigned char c = static_cast<unsigned char>(s[i]);
                    if (c >= 0x80) break;
                    o[i] = static_cast<char>(static_cast<unsigned char>(c - lo) < 26 ? (to_lower ? c + 32 : c - 32) : c);
                    ++i;
                }
                out.resize(base + i);
                if (i == s.size()) return;
            }
            out.reserve(out.size() + (s.size() - i));
            while (i < s.size()) {
                const unsigned char c = static_cast<unsigned char>(s[i]);
                if (c < 0x80) {
                    out.push_back(static_cast<char>(to_lower ? (c >= 'A' && c <= 'Z' ? c + 32 : c)
                                                             : (c >= 'a' && c <= 'z' ? c - 32 : c)));
                    ++i;
                    continue;
                }
                size_t start = i;
                uint32_t cp;
                if (!utf8_next(s, i, cp)) {           // not UTF-8: no Python str holds it
                    hipy_request_fallback();
                    out.append(s.substr(start, i - start));
                    continue;
                }
                if (to_lower && cp == 0x3A3) {
                    out.append(final_sigma(s, start, i) ? "\xcf\x82" : "\xcf\x83");     // ς or σ
                    continue;
                }
                const uint32_t* p = std::lower_bound(cps, cps + N, cp);
                if (p != cps + N && *p == cp) {
                    uint32_t a = at[p - cps];
                    out.append(pool + (a >> 8), a & 0xFF);
                } else {
                    out.append(s.substr(start, i - start));
                }
            }
        }

        inline std::string lower(std::string_view s) {
            if (s.size() == 1 && static_cast<unsigned char>(s[0]) < 0x80) {   // (s[0].lower())
                const unsigned char c = static_cast<unsigned char>(s[0]);
                return std::string(1, static_cast<char>(c - 'A' < 26u ? c | 0x20 : c));
            }
            std::string out;
            case_map_into(out, s, unicode_case::lower_cp, unicode_case::lower_at, unicode_case::lower_pool, true);
            return out;
        }

        // s[0].lower() + s[a:b] (hipy/opt/peepholes.py's _fuse_lower_first), only read: when s
        // starts with an ASCII character that is not a capital and a is 1, that is s's own bytes up
        // to character b -- no copy; otherwise built into `buf` (the call site's). An empty s
        // raises IndexError, as s[0] does.
        inline std::string_view lower_first_concat(std::string_view s, int64_t a, int64_t b, std::string& buf) {
            if (!s.empty()) {
                const unsigned char c = static_cast<unsigned char>(s[0]);
                if (c < 0x80 && static_cast<unsigned char>(c - 'A') >= 26 && a == 1) {
                    const std::string_view rest = substr_cp_view(s, a, b);     // (starts at byte 1)
                    return s.substr(0, 1 + rest.size());
                }
            }
            buf = lower(at_cp(s, 0));
            buf.append(substr_cp_view(s, a, b));
            return buf;
        }

        inline std::string upper(std::string_view s) {
            std::string out;
            case_map_into(out, s, unicode_case::upper_cp, unicode_case::upper_at, unicode_case::upper_pool, false);
            return out;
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

        // n <= 15 bytes from s to p without a call: two overlapping word moves (the bytes in
        // between are covered by both), reading and writing only [s, s + n) and [p, p + n)
        __attribute__((always_inline)) inline void small_copy(char* p, const char* s, size_t n) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            // one masked load and store: no branch on n (word lengths vary from call to call, so
            // a branch on them is mispredicted), and masked-off bytes are neither read nor written
            const __mmask16 m = static_cast<__mmask16>(_bzhi_u32(0xFFFFu, static_cast<unsigned>(n)));
            _mm_mask_storeu_epi8(p, m, _mm_maskz_loadu_epi8(m, s));
            return;
#endif
            if (n >= 8) {
                uint64_t a, b;
                std::memcpy(&a, s, 8); std::memcpy(&b, s + n - 8, 8);
                std::memcpy(p, &a, 8); std::memcpy(p + n - 8, &b, 8);
            } else if (n >= 4) {
                uint32_t a, b;
                std::memcpy(&a, s, 4); std::memcpy(&b, s + n - 4, 4);
                std::memcpy(p, &a, 4); std::memcpy(p + n - 4, &b, 4);
            } else if (n) {
                const char a = s[0], b = s[n / 2], c = s[n - 1];
                p[0] = a; p[n / 2] = b; p[n - 1] = c;
            }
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
            if (a.size() + b.size() <= 15) {
                // (a short result: in the inline buffer, by small_copy -- no out-of-line append)
                std::string out(a.size() + b.size(), '\0');
                small_copy(out.data(), a.data(), a.size());
                small_copy(out.data() + a.size(), b.data(), b.size());
                return out;
            }
            a.append(b);
            return std::move(a);
        }

        // a + b + c + ... (hipy/opt/peepholes.py's fuse_concat_chains): the total size computed
        // first and one buffer of exactly that size filled, instead of one new string per `+`.
        template <class... Ts>
        __attribute__((always_inline)) inline std::string concat_n(const Ts&... parts) {
            const std::string_view views[] = {std::string_view(parts)...};
            size_t n = 0;
            for (auto v : views) n += v.size();
            // short results (a date, a code): assembled on the stack and handed to the string's
            // own inline buffer in one copy -- no resize, no zero fill, no heap
            if (n <= 15) {
                // written straight into the string's inline buffer, each part by small_copy: a
                // libc memcpy call per part of unknown size (cleandate's 5) cost more than the rest
                std::string out(n, '\0');
                char* p = out.data();
                for (auto v : views) { small_copy(p, v.data(), v.size()); p += v.size(); }
                return out;
            }
            std::string out;
            auto fill = [&](char* p, size_t) {
                for (auto v : views) { std::memcpy(p, v.data(), v.size()); p += v.size(); }
                return n;
            };
#if defined(__cpp_lib_string_resize_and_overwrite)
            out.resize_and_overwrite(n, fill);
#else
            out.resize(n);
            fill(out.data(), n);
#endif
            return out;
        }
        // prefix + sep.join(v) (hipy/opt/peepholes.py's _fuse_join_loops): sized once, then filled.
        template <class Vec>
        inline std::string join_list(std::string_view prefix, std::string_view sep, const Vec& v) {
            size_t n = prefix.size() + (v.empty() ? 0 : sep.size() * (v.size() - 1));
            for (const auto& e : v) n += std::string_view(e).size();
            // (+2: room for a closing bracket json.dumps appends next, concat_move, without a
            // reallocation)
            std::string out = pooled_string(n + 2);
            out.append(prefix);
            bool first = true;
            for (const auto& e : v) {
                if (!first) out.append(sep);
                first = false;
                out.append(std::string_view(e));
            }
            return out;
        }
        // The same with the first part an owned, dead string (see concat_move): appended to in
        // place, so `acc = acc + a + b` in a loop stays an amortized append.
        template <class... Ts>
        inline std::string concat_n_move(std::string&& a, const Ts&... parts) {
            const std::string_view views[] = {std::string_view(parts)...};
            size_t n = a.size();
            for (auto v : views) n += v.size();
            a.reserve(n);
            for (auto v : views) a.append(v);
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
        // Python's int() of ASCII text, when std::from_chars alone does not read it: surrounding
        // whitespace, a '+', underscores between digits. kInvalid: int() raises for this text too;
        // kUndecided: text with non-ASCII characters (Unicode digits or whitespace), or a value
        // beyond 64 bits -- CPython's row.
        enum class IntParse { kOk, kInvalid, kUndecided };
        inline IntParse int_python_ascii(std::string_view s, int64_t& out) {
            // int() strips only ASCII " \t\n\v\f\r" (Py_ISSPACE) -- U+001C..U+001F are str
            // whitespace but make int() fail; non-ASCII whitespace is CPython's (kUndecided)
            auto ws = [](unsigned char c) { return c == ' ' || (c >= 0x09 && c <= 0x0D); };
            bool ascii = true;
            for (unsigned char c : s) {
                if (c >= 0x80) { ascii = false; continue; }
                if (!(ws(c) || (c >= '0' && c <= '9') || c == '_' || c == '+' || c == '-')) return IntParse::kInvalid;
            }
            if (!ascii) return IntParse::kUndecided;
            size_t i = 0, e = s.size();
            while (i < e && ws(s[i])) ++i;
            while (e > i && ws(s[e - 1])) --e;
            bool neg = false;
            if (i < e && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; ++i; }
            if (i == e) return IntParse::kInvalid;
            bool prev_digit = false;
            unsigned __int128 v = 0;
            for (size_t k = i; k < e; ++k) {
                if (s[k] >= '0' && s[k] <= '9') {
                    prev_digit = true;
                    v = v * 10 + (s[k] - '0');
                    if (v > (static_cast<unsigned __int128>(INT64_MAX) + 1)) return IntParse::kUndecided;
                    continue;
                }
                if (s[k] == '_' && prev_digit && k + 1 < e && s[k + 1] >= '0' && s[k + 1] <= '9') { prev_digit = false; continue; }
                return IntParse::kInvalid;
            }
            if (!neg && v > static_cast<unsigned __int128>(INT64_MAX)) return IntParse::kUndecided;
            out = neg ? static_cast<int64_t>(-static_cast<__int128>(v)) : static_cast<int64_t>(v);
            return IntParse::kOk;
        }

        inline bool try_int_from_string(std::string_view s, int64_t& out) {
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            if (ec == std::errc() && ptr == s.data() + s.size()) return true;
            switch (int_python_ascii(s, out)) {
                case IntParse::kOk: return true;
                case IntParse::kInvalid: return false;
                case IntParse::kUndecided: hipy_request_fallback(); return false;
            }
            return false;
        }

        inline int64_t int_from_string(std::string_view s) {
            int64_t v;
            auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec == std::errc::invalid_argument || ptr != s.data() + s.size()) {
                switch (int_python_ascii(s, v)) {
                    case IntParse::kOk: return v;
                    case IntParse::kInvalid: break;
                    case IntParse::kUndecided: hipy_request_fallback(); break;
                }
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
// ---------------------------------------------------------------------
// Perfect hash tables for read-only constant dicts and sets with string keys
// (hipy/opt/structure_specialization.py builds them at compile time; cppbackend emits the
// arrays). Each table offers the subset of the hash-map interface the lookups use: find()
// returning an entry pointer (->second) or end() == nullptr, contains(), count(). A probe reads
// only its own bytes. The hash functions must stay identical to structure_specialization.py's.
// ---------------------------------------------------------------------
namespace builtin {
    // itertools.combinations(pool, r), Python's order: each combination in `comb`, one buffer
    // reused for all of them (its strings' capacity too), handed to f, which returns "go on?".
    template <class E, class F>
    inline void combinations_for_each(const std::vector<E>& pool, int64_t r, F&& f) {
        if (r < 0) throw HipyError("r must be non-negative");
        const size_t n = pool.size(), k = static_cast<size_t>(r);
        if (k > n) return;
        std::vector<size_t> idx(k);
        auto comb = builtin::make_ref<std::vector<E>>(k);
        for (size_t i = 0; i < k; i++) { idx[i] = i; (*comb)[i] = pool[i]; }
        for (;;) {
            if (!f(comb)) return;
            size_t i = k;
            while (i > 0 && idx[i - 1] == i - 1 + n - k) --i;
            if (i == 0) return;
            ++idx[i - 1];
            for (size_t j = i; j < k; j++) idx[j] = idx[j - 1] + 1;
            for (size_t j = i - 1; j < k; j++) (*comb)[j] = pool[idx[j]];
        }
    }

    template <class E>
    inline builtin::ref_ptr<std::vector<builtin::ref_ptr<std::vector<E>>>> itertools_combinations(
            const std::vector<E>& pool, int64_t r) {
        auto out = builtin::make_ref<std::vector<builtin::ref_ptr<std::vector<E>>>>();
        combinations_for_each(pool, r, [&](const builtin::ref_ptr<std::vector<E>>& c) {
            out->push_back(builtin::make_ref<std::vector<E>>(*c));
            return true;
        });
        return out;
    }
}

namespace builtin {
    // k-means on one-dimensional data, as UDFBench's kmeans_iterative / kmeans_recursive run
    // scikit-learn's KMeans(n_clusters=k, max_iter, tol) on a column: k-means++ initialization
    // (2 + log k local trials, sklearn's), Lloyd iterations until the squared center shift is at
    // most tol * var(x) (sklearn's tolerance) or max_iter, an empty cluster re-seeded at the point
    // farthest from its center, and a final assignment to the final centers. The fit is repeated
    // -- `refits` more times at most -- until two consecutive fits' centers are np.allclose
    // (atol = tol, rtol = 1e-5); the last fit's labels are returned. A fixed seed: the same
    // input gives the same clusters (scikit-learn here draws from NumPy's global RNG instead, so
    // the two agree as clusterings, not label for label).
    struct KMeans1D {
        std::vector<double> centers;
        std::vector<int64_t> labels;
    };

    inline void kmeans1d_assign(const std::vector<double>& x, const std::vector<double>& c, std::vector<int64_t>& lab) {
        const size_t k = c.size();
        lab.resize(x.size());
        for (size_t i = 0; i < x.size(); i++) {
            size_t best = 0;
            double bd = (x[i] - c[0]) * (x[i] - c[0]);
            for (size_t j = 1; j < k; j++) {
                const double d = (x[i] - c[j]) * (x[i] - c[j]);
                if (d < bd) { bd = d; best = j; }
            }
            lab[i] = static_cast<int64_t>(best);
        }
    }

    inline KMeans1D kmeans1d_fit(const std::vector<double>& x, size_t k, int64_t max_iter, double tol, std::mt19937_64& rng) {
        const size_t n = x.size();
        KMeans1D r;
        // k-means++ (sklearn's _kmeans_plusplus: greedy, 2 + floor(log k) candidates per center)
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const size_t trials = 2 + static_cast<size_t>(std::log(static_cast<double>(k)));
        r.centers.push_back(x[static_cast<size_t>(U(rng) * n) % n]);
        std::vector<double> d2(n), cand_d2(n), best_d2(n);
        for (size_t i = 0; i < n; i++) d2[i] = (x[i] - r.centers[0]) * (x[i] - r.centers[0]);
        while (r.centers.size() < k) {
            std::vector<double> cum(n);
            double pot = 0;
            for (size_t i = 0; i < n; i++) { pot += d2[i]; cum[i] = pot; }
            double best_pot = std::numeric_limits<double>::infinity(), best_c = x[0];
            for (size_t t = 0; t < trials; t++) {
                const double u = U(rng) * pot;
                size_t idx = static_cast<size_t>(std::upper_bound(cum.begin(), cum.end(), u) - cum.begin());
                if (idx >= n) idx = n - 1;
                const double c = x[idx];
                double p = 0;
                for (size_t i = 0; i < n; i++) { cand_d2[i] = std::min(d2[i], (x[i] - c) * (x[i] - c)); p += cand_d2[i]; }
                if (p < best_pot) { best_pot = p; best_c = c; best_d2.swap(cand_d2); }
            }
            r.centers.push_back(best_c);
            d2.swap(best_d2);
            best_d2.assign(n, 0.0);
        }
        // tolerance relative to the data's variance (sklearn's _tolerance)
        double mean = 0;
        for (double v : x) mean += v;
        mean /= static_cast<double>(n);
        double var = 0;
        for (double v : x) var += (v - mean) * (v - mean);
        var /= static_cast<double>(n);
        const double tol_abs = var * tol;
        std::vector<double> sum(k);
        std::vector<int64_t> cnt(k);
        for (int64_t it = 0; it < max_iter; it++) {
            kmeans1d_assign(x, r.centers, r.labels);
            std::fill(sum.begin(), sum.end(), 0.0);
            std::fill(cnt.begin(), cnt.end(), 0);
            for (size_t i = 0; i < n; i++) { sum[r.labels[i]] += x[i]; cnt[r.labels[i]]++; }
            std::vector<double> next(k);
            for (size_t j = 0; j < k; j++) {
                if (cnt[j] > 0) { next[j] = sum[j] / static_cast<double>(cnt[j]); continue; }
                // an empty cluster: the point farthest from its center
                size_t far = 0; double fd = -1;
                for (size_t i = 0; i < n; i++) {
                    const double d = (x[i] - r.centers[r.labels[i]]) * (x[i] - r.centers[r.labels[i]]);
                    if (d > fd) { fd = d; far = i; }
                }
                next[j] = x[far];
            }
            double shift = 0;
            for (size_t j = 0; j < k; j++) shift += (next[j] - r.centers[j]) * (next[j] - r.centers[j]);
            r.centers.swap(next);
            if (shift <= tol_abs) break;
        }
        kmeans1d_assign(x, r.centers, r.labels);
        return r;
    }

    inline bool allclose(const std::vector<double>& a, const std::vector<double>& b, double atol, double rtol = 1e-5) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); i++)
            if (!(std::fabs(a[i] - b[i]) <= atol + rtol * std::fabs(b[i]))) return false;
        return true;
    }

    // UDFBench's loop around the fit: refit until two fits agree (allclose) or `max_fits`.
    inline builtin::ref_ptr<std::vector<int64_t>> kmeans1d_labels(const std::vector<double>& x, int64_t k,
                                                                  int64_t max_iter, double tol, int64_t max_fits) {
        if (k <= 0 || static_cast<size_t>(k) > x.size()) {
            // scikit-learn raises for fewer points than clusters
            hipy_request_fallback();
            return builtin::make_ref<std::vector<int64_t>>();
        }
        std::mt19937_64 rng(0x5EEDULL);
        KMeans1D cur = kmeans1d_fit(x, static_cast<size_t>(k), max_iter, tol, rng);
        for (int64_t f = 1; f < max_fits; f++) {
            KMeans1D next = kmeans1d_fit(x, static_cast<size_t>(k), max_iter, tol, rng);
            const bool same = allclose(cur.centers, next.centers, tol);
            cur = std::move(next);
            if (same) break;
        }
        return builtin::make_ref<std::vector<int64_t>>(std::move(cur.labels));
    }
}

namespace builtin::phf {
    inline constexpr uint64_t mix(uint64_t x) {
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    // (hipy/opt/structure_specialization.py's hash_bytes, which HashedTable is built with)
    inline uint64_t hash_bytes(std::string_view s) {
        const size_t n = s.size();
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xC2B2AE3D27D4EB4FULL);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t c;
            std::memcpy(&c, s.data() + i, 8);
            h = (h ^ c) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
        }
        if (i < n) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(
                _mm_maskz_loadu_epi8(static_cast<__mmask16>((1u << (n - i)) - 1u), s.data() + i)));
#else
            uint64_t c = 0;
            std::memcpy(&c, s.data() + i, n - i);
#endif
            h = (h ^ c) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
        }
        return mix(h);
    }

    // a == b for a table's key `a` (static storage) and a probe `b`: up to 16 bytes, one masked
    // compare instead of a memcmp call
    inline bool key_equal(std::string_view a, std::string_view b) {
        if (a.size() != b.size()) return false;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        if (a.size() <= 16) {
            const __mmask16 m = static_cast<__mmask16>(_bzhi_u32(0xFFFFu, static_cast<unsigned>(a.size())));
            return _mm_mask_cmpneq_epi8_mask(m, _mm_maskz_loadu_epi8(m, a.data()), _mm_maskz_loadu_epi8(m, b.data())) == 0;
        }
#endif
        return std::memcmp(a.data(), b.data(), a.size()) == 0;
    }

    // up to 7 bytes, little-endian, the length in the top byte (only s.size() bytes are read)
    inline uint64_t pack7(std::string_view s) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        // one masked load of exactly s.size() bytes: a variable-length memcpy into k was a libc
        // call and, read back right away as one 64-bit value, a failed store-to-load forward
        const uint64_t k = static_cast<uint64_t>(_mm_cvtsi128_si64(
            _mm_maskz_loadu_epi8(static_cast<__mmask16>((1u << s.size()) - 1u), s.data())));
#else
        uint64_t k = 0;
        std::memcpy(&k, s.data(), s.size());
#endif
        return k | (static_cast<uint64_t>(s.size()) << 56);
    }

    template <class V>
    struct Entry { V second; };

    // What a value referring to a table is: a pointer to the process-lifetime constant. An alias, so
    // that `const Ref<T>&` (a by-reference record member) stays well-formed.
    template <class T>
    using Ref = const T*;

    // Every key at most 7 bytes: slot = (pack7(key) * mul) >> shift, collision-free over the keys.
    // Empty slots hold ~0, which no packed key equals (its top byte is at most 7).
    template <class V>
    struct PackedTable {
        const uint64_t* keys;
        const Entry<V>* entries;        // nullptr for a set
        uint64_t mul;
        unsigned shift;
        size_t maxlen;

        int64_t index(std::string_view s) const {
            if (s.size() > maxlen) return -1;
            const uint64_t k = pack7(s);
            const size_t i = static_cast<size_t>((k * mul) >> shift);
            return keys[i] == k ? static_cast<int64_t>(i) : -1;
        }
        const Entry<V>* find(std::string_view s) const { int64_t i = index(s); return i < 0 ? nullptr : entries + i; }
        const Entry<V>* end() const { return nullptr; }
        bool contains(std::string_view s) const { return index(s) >= 0; }
        size_t count(std::string_view s) const { return index(s) >= 0; }
    };

    // A key longer than 7 bytes: the same one-multiplier table over the key's 64-bit hash,
    // slot = (hash_bytes(key) * mul) >> shift, collision-free over the keys. Each slot holds its
    // key's hash beside the key: a probe whose hash differs (most misses) is rejected without
    // touching the key; an empty slot's key has no data, so even an equal hash cannot match it.
    template <class V>
    struct HashedTable {
        const uint64_t* hashes;
        const std::string_view* keys;
        const Entry<V>* entries;        // nullptr for a set
        uint64_t mul;
        unsigned shift;
        size_t maxlen;

        int64_t index(std::string_view s) const {
            if (s.size() > maxlen) return -1;
            const uint64_t h = hash_bytes(s);
            const size_t i = static_cast<size_t>((h * mul) >> shift);
            return hashes[i] == h && keys[i].data() != nullptr && key_equal(keys[i], s) ? static_cast<int64_t>(i) : -1;
        }
        const Entry<V>* find(std::string_view s) const { int64_t i = index(s); return i < 0 ? nullptr : entries + i; }
        const Entry<V>* end() const { return nullptr; }
        bool contains(std::string_view s) const { return index(s) >= 0; }
        size_t count(std::string_view s) const { return index(s) >= 0; }
    };

    // An ordinary hash set (builtin::string_set: open addressing, each key's hash beside it) as a
    // table: any key set a perfect hash table cannot hold (more than 128 keys, or no collision-free
    // multiplier found), and every table with perfect hashing switched off ("perfect_hash", the
    // paper's progressive measurement), alone or as a tier. Keys and entries in key order; the set
    // is built once, when the constant is initialized.
    template <class V>
    struct HashSetTable {
        builtin::string_set set;
        const Entry<V>* entries;        // nullptr for a set
        HashSetTable(const std::string_view* keys, size_t n, const Entry<V>* e) : entries(e) {
            set.reserve(n);
            for (size_t i = 0; i < n; i++) set.insert(keys[i]);
        }
        int64_t index(std::string_view s) const {
            auto it = set.find(s);
            return it == set.end() ? -1 : static_cast<int64_t>(it - set.begin());
        }
        const Entry<V>* find(std::string_view s) const { int64_t i = index(s); return i < 0 ? nullptr : entries + i; }
        const Entry<V>* end() const { return nullptr; }
        bool contains(std::string_view s) const { return set.contains(s); }
        size_t count(std::string_view s) const { return set.contains(s) ? 1 : 0; }
    };

    // Two tiers (hipy/opt/structure_specialization.py, with predicted hot keys): the keys the
    // workload looks up most -- predicted, e.g. a stop list's English function words -- in a small
    // table of their own, probed first, the rest behind it. A hot key is answered by the cheap
    // small table (usually a PackedTable: one multiply, one load; a HashedTable if a hot key is
    // longer than 7 bytes); any other key pays one extra
    // probe of it. Both tiers are ordinary tables; `find` returns the entry of whichever has it.
    template <class V, class Hot, class Cold>
    struct Tiered {
        const Hot* hot;
        const Cold* cold;
        const Entry<V>* find(std::string_view s) const {
            const Entry<V>* e = hot->find(s);
            return e != nullptr ? e : cold->find(s);
        }
        const Entry<V>* end() const { return nullptr; }
        bool contains(std::string_view s) const { return hot->contains(s) || cold->contains(s); }
        size_t count(std::string_view s) const { return contains(s); }
    };


    // A Bloom filter in front of a table (hipy/opt/structure_specialization.py's build_bloom): 1024
    // 64-bit blocks; a key sets two bits of one block, all three chosen by bloom_hash of its first
    // 8 bytes and its length. A key the filter rules out is in no table -- only misses are skipped,
    // never answers changed. Tested 8 keys at a time by filter_join_lookup below.
    inline uint64_t bloom_hash(uint64_t first8, uint64_t len) {
        uint64_t h = (first8 ^ (len * 0x9E3779B97F4A7C15ULL)) * 0xD6E8FEB86659FD93ULL;
        return h ^ (h >> 32);
    }
    template <class Inner>
    struct Filtered {
        const uint64_t* bloom;          // 1024 blocks
        const Inner* inner;
        bool maybe(std::string_view s) const {
            uint64_t x = 0;
            const size_t n = s.size() < 8 ? s.size() : 8;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            x = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_maskz_loadu_epi8(static_cast<__mmask16>((1u << n) - 1u), s.data())));
#else
            std::memcpy(&x, s.data(), n);
#endif
            const uint64_t h = bloom_hash(x, s.size());
            const uint64_t need = (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63));
            return (bloom[(h >> 54) & 1023] & need) == need;
        }
        auto find(std::string_view s) const -> decltype(inner->find(s)) { return maybe(s) ? inner->find(s) : nullptr; }
        auto end() const -> decltype(inner->end()) { return inner->end(); }
        bool contains(std::string_view s) const { return maybe(s) && inner->contains(s); }
        size_t count(std::string_view s) const { return contains(s); }
    };

    template <class T> struct tiered_parts { static constexpr bool tiered = false; using Hot = void; using Cold = T; };
    template <class V, class H, class C> struct tiered_parts<Tiered<V, H, C>> {
        static constexpr bool tiered = true; using Hot = H; using Cold = C;
    };
    template <class T> struct filtered_parts { static constexpr bool filtered = false; };
    template <class I> struct filtered_parts<Filtered<I>> { static constexpr bool filtered = true; using Inner = I; };
    template <class T> struct is_packed : std::false_type {};
    template <class V> struct is_packed<PackedTable<V>> : std::true_type {};
}

namespace builtin::string {
    // sep_join.join(k for k in s.split(sep) if <k non-empty and> <k or k[0].lower() + k[1:]> (not) in T)
    // (hipy/opt/stream_producers.py's batch_filter_joins): the whole split at once, then the
    // lookups in batches of 8 --
    //   1. the pieces: the separator's positions found 64 bytes at a time and packed out with a
    //      compress, the pieces' starts and lengths computed from them 16 at a time;
    //   2. per 8 pieces, by SIMD: each piece's first 8 bytes gathered (the first one lowered for
    //      k[0].lower()), the hot tier of a two-tier table (T a builtin::phf::Tiered with a
    //      PackedTable in front: the predicted hot keys) probed for all 8 at once, then the Bloom
    //      filter of the table behind it, if it has one; the pieces neither answers go on a list;
    //   3. the main table probed for the pieces on that list, one loop of known length;
    //   4. the output written without a branch per piece: sep_join and the piece always copied,
    //      the end advanced only if the piece is kept.
    // A piece whose key cannot be formed by SIMD (k[0].lower() of a non-ASCII first character) is
    // looked up the ordinary way, in the whole table. Returns ("no piece was kept", the result).
    struct FilterJoinScratch {
        std::string text, out, key;
        std::vector<uint32_t> sp, start, len, list_cold, list_full;
        std::vector<uint8_t> hit;
    };
    inline FilterJoinScratch& filter_join_scratch() { return hipy_tls<FilterJoinScratch>(); }

    template <class Table>
    inline std::pair<bool, std::string> filter_join_lookup(std::string_view s_in, std::string_view split_sep, std::string_view join,
                                                           std::string_view prefix, const Table& table,
                                                           bool negate, bool nonempty, bool lower_first) {
        using Parts = phf::tiered_parts<Table>;
        FilterJoinScratch& w = filter_join_scratch();
        // (a copy with 16 bytes of slack: the gathers below read 8 bytes at every piece's start)
        w.text.assign(s_in.data(), s_in.size());
        w.text.append(16, '\0');
        const char* base = w.text.data();
        const size_t n = s_in.size();
        const size_t cap = n + 48;
        if (w.sp.size() < cap) { w.sp.resize(cap); w.start.resize(cap); w.len.resize(cap); w.list_cold.resize(cap); w.list_full.resize(cap); w.hit.resize(cap); }
        // 1. the separator's positions, then the pieces
        uint32_t* sp = w.sp.data();
        size_t ns = 0;
        sp[ns++] = static_cast<uint32_t>(-1);
        const char sc = split_sep[0];
#if defined(__AVX512BW__) && defined(__AVX512VBMI2__)
        const __m512i vsep = _mm512_set1_epi8(sc);
        const __m512i iota = _mm512_set_epi8(63,62,61,60,59,58,57,56,55,54,53,52,51,50,49,48,47,46,45,44,43,42,41,40,39,38,37,36,35,34,33,32,
                                             31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
        for (size_t i = 0; i < n; i += 64) {
            const size_t m0 = n - i < 64 ? n - i : 64;
            const __mmask64 lm = _bzhi_u64(~0ULL, static_cast<unsigned>(m0));
            const __mmask64 m = _mm512_mask_cmpeq_epi8_mask(lm, _mm512_maskz_loadu_epi8(lm, base + i), vsep);
            const __m512i pos8 = _mm512_maskz_compress_epi8(m, iota);
            const unsigned cnt = static_cast<unsigned>(__builtin_popcountll(m));
            const __m512i off = _mm512_set1_epi32(static_cast<int>(i));
            for (unsigned q = 0; q < cnt; q += 16) {
                const __m512i part = q < 16 ? pos8 : q < 32 ? _mm512_shuffle_i32x4(pos8, pos8, 0x55)
                                   : q < 48 ? _mm512_shuffle_i32x4(pos8, pos8, 0xAA) : _mm512_shuffle_i32x4(pos8, pos8, 0xFF);
                _mm512_storeu_si512(sp + ns + q, _mm512_add_epi32(off, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(part, 0))));
            }
            ns += cnt;
        }
#else
        for (size_t i = 0; i < n; i++) if (base[i] == sc) sp[ns++] = static_cast<uint32_t>(i);
#endif
        sp[ns++] = static_cast<uint32_t>(n);
        uint32_t* st = w.start.data();
        uint32_t* ln = w.len.data();
        size_t nw = 0;
        for (size_t k = 0; k + 1 < ns; k++) {
            const uint32_t a = sp[k] + 1, l = sp[k + 1] - a;
            st[nw] = a; ln[nw] = l;
            nw += !(nonempty && l == 0);            // (an empty piece is dropped when it is filtered out anyway)
        }
        for (size_t j = nw; j < nw + 8; j++) { st[j] = 0; ln[j] = 0; }
        uint8_t* hit = w.hit.data();
        std::memset(hit, 0, nw + 8);
        // 2. per 8 pieces: hot tier, Bloom filter, the lists
        size_t ncold = 0, nfull = 0;
        // (a hot tier the SIMD test cannot probe -- not a PackedTable -- : every piece the whole way)
        constexpr bool hot_ok = !Parts::tiered || phf::is_packed<typename Parts::Hot>::value;
        // (AVX-512 F/BW/VL/DQ only, the instructions this step uses: on a CPU without VBMI2, e.g.
        // Skylake-SP or Cascade Lake, step 1 finds the separators the scalar way, and this step still
        // runs by SIMD -- as lookup_costs_bench.cpp measures it, and so the hot-tier cost model assumes)
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
        constexpr bool simd = hot_ok;
#else
        constexpr bool simd = false;
#endif
        if constexpr (simd) {
            const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0);
            for (size_t b = 0; b < nw; b += 8) {
                const unsigned valid = (1u << (nw - b < 8 ? nw - b : 8)) - 1;
                const __m512i vst = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + b)));
                const __m512i vln = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ln + b)));
                __m512i v = _mm512_i64gather_epi64(vst, reinterpret_cast<const long long*>(base), 1);
                const __m512i bits = _mm512_slli_epi64(_mm512_min_epu64(vln, _mm512_set1_epi64(8)), 3);
                v = _mm512_and_si512(v, _mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(bits, _mm512_set1_epi64(64)),
                    _mm512_sub_epi64(_mm512_sllv_epi64(_mm512_set1_epi64(1), bits), _mm512_set1_epi64(1)), _mm512_set1_epi64(-1)));
                const __m512i c0 = _mm512_and_si512(v, _mm512_set1_epi64(0xFF));
                // the key's first 8 bytes are v: always for k itself, for k[0].lower() + k[1:] when
                // k starts with an ASCII character (the capital lowered)
                __mmask8 simd_key = static_cast<__mmask8>(valid);
                if (lower_first) {
                    const __mmask8 cap = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(c0, _mm512_set1_epi64('A')), _mm512_set1_epi64(26));
                    v = _mm512_mask_or_epi64(v, cap, v, _mm512_set1_epi64(0x20));
                    simd_key &= _mm512_cmplt_epu64_mask(c0, _mm512_set1_epi64(0x80)) | _mm512_cmpeq_epi64_mask(vln, _mm512_setzero_si512());
                }
                unsigned h = 0, cold = simd_key;
                if constexpr (Parts::tiered) {
                    if constexpr (phf::is_packed<typename Parts::Hot>::value) {
                        const auto& hot = *table.hot;
                        const __mmask8 ok = simd_key & _mm512_cmple_epu64_mask(vln, _mm512_set1_epi64(static_cast<long long>(hot.maxlen)));
                        const __m512i K = _mm512_or_si512(v, _mm512_slli_epi64(vln, 56));
                        const __m512i slot = _mm512_srl_epi64(_mm512_mullo_epi64(K, _mm512_set1_epi64(static_cast<long long>(hot.mul))),
                                                              _mm_cvtsi32_si128(static_cast<int>(hot.shift)));
                        h = _mm512_mask_cmpeq_epi64_mask(ok, _mm512_mask_i64gather_epi64(_mm512_set1_epi64(-1), ok, slot,
                                                         reinterpret_cast<const long long*>(hot.keys), 8), K);
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(hit + b), _mm_maskz_set1_epi8(static_cast<__mmask16>(h), 1));
                        cold &= ~h;
                    }
                }
                using Behind = typename Parts::Cold;        // (the table itself when it has no tiers)
                if constexpr (phf::filtered_parts<Behind>::filtered) {
                    const uint64_t* bloom = [&]() { if constexpr (Parts::tiered) return table.cold->bloom; else return table.bloom; }();
                    __m512i x = _mm512_xor_si512(v, _mm512_mullo_epi64(vln, _mm512_set1_epi64(static_cast<long long>(0x9E3779B97F4A7C15ULL))));
                    x = _mm512_mullo_epi64(x, _mm512_set1_epi64(static_cast<long long>(0xD6E8FEB86659FD93ULL)));
                    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 32));
                    const __m512i blk = _mm512_i64gather_epi64(_mm512_and_si512(_mm512_srli_epi64(x, 54), _mm512_set1_epi64(1023)),
                                                               reinterpret_cast<const long long*>(bloom), 8);
                    const __m512i need = _mm512_or_si512(_mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_and_si512(x, _mm512_set1_epi64(63))),
                                                         _mm512_sllv_epi64(_mm512_set1_epi64(1), _mm512_and_si512(_mm512_srli_epi64(x, 6), _mm512_set1_epi64(63))));
                    cold &= _mm512_cmpeq_epi64_mask(_mm512_and_si512(blk, need), need);
                }
                const __m512i idx = _mm512_add_epi32(lane, _mm512_set1_epi32(static_cast<int>(b)));
                _mm512_mask_compressstoreu_epi32(w.list_cold.data() + ncold, static_cast<__mmask16>(cold), idx);
                ncold += static_cast<unsigned>(__builtin_popcount(cold));
                const unsigned full = valid & ~simd_key;
                _mm512_mask_compressstoreu_epi32(w.list_full.data() + nfull, static_cast<__mmask16>(full), idx);
                nfull += static_cast<unsigned>(__builtin_popcount(full));
            }
        } else {
            for (size_t j = 0; j < nw; j++) w.list_full[nfull++] = static_cast<uint32_t>(j);
        }
        // 3. the main table, for the pieces on the lists
        char kbuf[40];
        auto key_of = [&](uint32_t j) -> std::string_view {
            const std::string_view k(base + st[j], ln[j]);
            if (!lower_first) return k;
            const unsigned char c = static_cast<unsigned char>(k[0]);
            if (c >= 0x80) return lower_first_concat(k, 1, char_length(k), w.key);
            if (static_cast<unsigned char>(c - 'A') >= 26) return k;
            if (k.size() <= 32) {
                std::memcpy(kbuf, k.data(), k.size());
                kbuf[0] = static_cast<char>(c | 0x20);
                return std::string_view(kbuf, k.size());
            }
            w.key.assign(k); w.key[0] = static_cast<char>(c | 0x20); return w.key;
        };
        if (ncold) {
            const auto& behind = [&]() -> const auto& {
                if constexpr (Parts::tiered) {
                    if constexpr (phf::filtered_parts<typename Parts::Cold>::filtered) return *table.cold->inner;
                    else return *table.cold;
                } else {
                    if constexpr (phf::filtered_parts<Table>::filtered) return *table.inner;
                    else return table;
                }
            }();
            for (size_t i = 0; i < ncold; i++) { const uint32_t j = w.list_cold[i]; hit[j] = behind.count(key_of(j)) > 0; }
        }
        for (size_t i = 0; i < nfull; i++) { const uint32_t j = w.list_full[i]; hit[j] = table.count(key_of(j)) > 0; }
        // 4. the output: " piece" written for every piece, the end advanced only past kept ones
        const size_t js = join.size();
        w.out.resize(prefix.size() + n + nw * js + 64);
        char* o = w.out.data();
        std::memcpy(o, prefix.data(), prefix.size());
        size_t pos = prefix.size();
        for (size_t j = 0; j < nw; j++) {
            const size_t l = ln[j];
            const bool keep = (hit[j] != 0) != negate;
            if (js == 1) o[pos] = join[0]; else std::memcpy(o + pos, join.data(), js);
            if (l <= 32) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                const __mmask32 m = _bzhi_u32(~0u, static_cast<unsigned>(l));
                _mm256_mask_storeu_epi8(o + pos + js, m, _mm256_maskz_loadu_epi8(m, base + st[j]));
#else
                std::memcpy(o + pos + js, base + st[j], l);
#endif
            } else {
                std::memcpy(o + pos + js, base + st[j], l);
            }
            pos += keep * (js + l);
        }
        // (the separator in front of the first kept piece is dropped)
        if (pos == prefix.size()) return {true, std::string(prefix)};
        std::string out;
        out.reserve(pos - js);
        out.append(prefix);
        out.append(o + prefix.size() + js, pos - prefix.size() - js);
        return {false, std::move(out)};
    }

}

#include "builtin_pyformat.h"
#include "builtin_datetime.h"

#endif //BUILTIN_H
