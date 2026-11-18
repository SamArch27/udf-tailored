// Python's formatting and a few str/float operations, exactly as CPython computes them:
// format(value, spec) / f"{value:spec}" / "%..." % value (hipy/lib/builtins.py's format, the spec
// parsed at compile time into a Spec), round(x, n), str.lstrip/rstrip/strip(chars), str.zfill,
// str.translate of an ASCII table. Included by builtin.h.
#ifndef HIPY_BUILTIN_PYFORMAT_H
#define HIPY_BUILTIN_PYFORMAT_H

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace builtin {
    // A value the compiler cannot see through: a libm call on it is made at run time by glibc,
    // as CPython makes it -- not evaluated at compile time with a constant argument (GCC: by
    // MPFR, correctly rounded, where glibc can be one unit in the last place off) nor rewritten
    // (GCC turns pow(x, 2.0) into x*x)
    inline double opaque(double x) {
        asm("" : "+x"(x));
        return x;
    }
    inline double libm_pow(double x, double y) {
        return std::pow(opaque(x), opaque(y));
    }
}

namespace builtin::pyfmt {

    // One parsed format spec (Python's format-specification mini-language, as hipy/lib/
    // builtins.py's _parse_format_spec accepts it): [[fill]align][sign][0][width][,|_][.precision][type]
    struct Spec {
        char fill;          // ' ' unless given (or '0' with the 0 flag and no align)
        char align;         // '<' '>' '^' '=' or 0: the type's default ('<' text, '>' numbers)
        char sign;          // '-' '+' ' '
        int width;          // -1: none
        char grouping;      // ',' '_' or 0
        int precision;      // -1: none
        char type;          // 'd' 'f' 'F' 's' or 0
    };

    inline int64_t code_points(std::string_view s) {
        int64_t n = 0;
        for (unsigned char c : s) n += (c & 0xC0) != 0x80;
        return n;
    }

    // `body` padded to the spec's width with its fill, aligned; `sign_len` leading characters of
    // body are the sign, which '=' alignment keeps in front of the padding
    inline std::string pad(std::string body, const Spec &sp, char default_align, size_t sign_len) {
        if (sp.width < 0) return body;
        int64_t len = code_points(body);
        if (len >= sp.width) return body;
        size_t fill = static_cast<size_t>(sp.width - len);
        char align = sp.align ? sp.align : default_align;
        switch (align) {
            case '<': body.append(fill, sp.fill); return body;
            case '^': {
                size_t left = fill / 2;
                return std::string(left, sp.fill) + body + std::string(fill - left, sp.fill);
            }
            case '=': return body.substr(0, sign_len) + std::string(fill, sp.fill) + body.substr(sign_len);
            default: return std::string(fill, sp.fill) + body;
        }
    }

    // digits grouped by threes from the right with `sep` (Python's ',' / '_' for decimal types)
    inline std::string group(std::string_view digits, char sep) {
        if (!sep || digits.size() <= 3) return std::string(digits);
        std::string out;
        size_t first = digits.size() % 3;
        if (first == 0) first = 3;
        out.append(digits.substr(0, first));
        for (size_t i = first; i < digits.size(); i += 3) {
            out.push_back(sep);
            out.append(digits.substr(i, 3));
        }
        return out;
    }

    inline std::string sign_of(bool negative, char sign) {
        if (negative) return "-";
        if (sign == '+') return "+";
        if (sign == ' ') return " ";
        return "";
    }

    // format(int, spec): type 'd' or none
    inline std::string format_int(int64_t v, const Spec &sp) {
        bool neg = v < 0;
        uint64_t mag = neg ? (0 - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        char buf[32];
        auto r = std::to_chars(buf, buf + sizeof(buf), mag);
        std::string s = sign_of(neg, sp.sign);
        size_t sl = s.size();
        // (zero padding together with grouping is not accepted: _parse_format_spec)
        s += group(std::string_view(buf, r.ptr - buf), sp.grouping);
        return pad(std::move(s), sp, '>', sl);
    }

    // format(float, spec): type 'f' / 'F' (precision 6 unless given) or none without precision
    // (then repr's digits, float_to_string)
    template <class ReprFn>
    inline std::string format_float(double v, const Spec &sp, ReprFn repr) {
        bool neg = std::signbit(v);
        std::string body;
        if (std::isnan(v)) {
            body = sp.type == 'F' ? "NAN" : "nan";
            neg = false;
        } else if (std::isinf(v)) {
            body = sp.type == 'F' ? "INF" : "inf";
        } else if (sp.type == 'f' || sp.type == 'F') {
            int prec = sp.precision < 0 ? 6 : sp.precision;
            // (std::to_chars with a precision: the exact binary value correctly rounded, ties to
            // even -- what CPython's dtoa mode 3 gives)
            std::string buf(static_cast<size_t>(330 + prec), '\0');
            auto r = std::to_chars(buf.data(), buf.data() + buf.size(), neg ? -v : v, std::chars_format::fixed, prec);
            body.assign(buf.data(), r.ptr);
        } else {
            body = repr(neg ? -v : v);
        }
        if (sp.grouping) {
            size_t dot = body.find_first_of(".eE");
            if (dot == std::string::npos) dot = body.size();
            body = group(std::string_view(body).substr(0, dot), sp.grouping) + body.substr(dot);
        }
        std::string s = sign_of(neg, sp.sign);
        size_t sl = s.size();
        return pad(s + body, sp, '>', sl);
    }

    // format(str, spec): type 's' or none
    inline std::string format_str(std::string_view v, const Spec &sp) {
        std::string body;
        if (sp.precision >= 0) {
            // the first `precision` characters
            int64_t n = 0;
            size_t i = 0;
            for (; i < v.size(); ++i) {
                if ((static_cast<unsigned char>(v[i]) & 0xC0) != 0x80) {
                    if (n == sp.precision) break;
                    ++n;
                }
            }
            body.assign(v.substr(0, i));
        } else {
            body.assign(v);
        }
        return pad(std::move(body), sp, '<', 0);
    }

    // round(x, ndigits) for a float and ndigits >= 0: CPython's double_round -- the correctly
    // rounded decimal string (ties to even on the exact value) read back. Large ndigits change
    // nothing (CPython: x itself beyond the 17 significant digits a double has).
    inline double round_ndigits(double x, int64_t ndigits) {
        if (!std::isfinite(x) || x == 0.0 || ndigits > 323) return x;
        char buf[700];
        auto r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::fixed, static_cast<int>(ndigits));
        double out = 0.0;
        std::from_chars(buf, r.ptr, out);
        // (a result that rounds to zero keeps x's sign, as CPython's does)
        if (out == 0.0) return std::copysign(0.0, x);
        return out;
    }

    // round(x) for a float: the nearest integer, ties to even (Python's round with no ndigits)
    inline double round_half_even(double x) {
        double r = std::nearbyint(x);       // (the default rounding mode: to nearest, ties to even)
        return r;
    }

    // str.lstrip/rstrip/strip(chars) with an ASCII `chars`: byte by byte (an ASCII byte is never
    // part of a longer UTF-8 character)
    inline std::string_view lstrip_chars(std::string_view s, std::string_view chars) {
        size_t i = 0;
        while (i < s.size() && chars.find(s[i]) != std::string_view::npos) ++i;
        return s.substr(i);
    }
    inline std::string_view rstrip_chars(std::string_view s, std::string_view chars) {
        size_t n = s.size();
        while (n > 0 && chars.find(s[n - 1]) != std::string_view::npos) --n;
        return s.substr(0, n);
    }

    // sorted(s) for a str: its characters (code points, each one UTF-8 sequence), in order --
    // UTF-8's byte order is code point order
    template <class Vec>
    inline void sorted_chars_into(Vec &out, std::string_view s) {
        out.clear();
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            size_t j = i + 1;
            while (j < s.size() && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) ++j;
            out.emplace_back(s.substr(i, j - i));
            i = j;
        }
        std::sort(out.begin(), out.end());
    }

    // str.zfill(width)
    inline std::string zfill(std::string_view s, int64_t width) {
        int64_t len = code_points(s);
        if (len >= width) return std::string(s);
        size_t fill = static_cast<size_t>(width - len);
        if (!s.empty() && (s[0] == '+' || s[0] == '-'))
            return std::string(1, s[0]) + std::string(fill, '0') + std::string(s.substr(1));
        return std::string(fill, '0') + std::string(s);
    }

    // str.translate(str.maketrans(from, to)) for ASCII `from` and `to` of one length: each byte
    // of `from` replaced by the byte of `to` at its (last) position
    inline std::string translate(std::string_view s, std::string_view from, std::string_view to) {
        unsigned char map[128];
        for (int c = 0; c < 128; ++c) map[c] = static_cast<unsigned char>(c);
        for (size_t i = 0; i < from.size() && i < to.size(); ++i)
            map[static_cast<unsigned char>(from[i]) & 0x7F] = static_cast<unsigned char>(to[i]);
        std::string out(s);
        for (auto &c : out) {
            unsigned char u = static_cast<unsigned char>(c);
            if (u < 128) c = static_cast<char>(map[u]);
        }
        return out;
    }

    // float(s) as CPython parses it, for ASCII text (other text: CPython's row -- Unicode
    // whitespace and digits): Python's whitespace around, a sign, then digits with single
    // underscores between them, a point, an exponent -- or inf / infinity / nan in any case.
    // 1: parsed into out; 0: not a float literal (ValueError); -1: not ASCII
    inline int parse_float(std::string_view s, double &out) {
        for (unsigned char c : s) if (c >= 0x80) return -1;
        auto ws = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); };
        size_t b = 0, e = s.size();
        while (b < e && ws(s[b])) ++b;
        while (e > b && ws(s[e - 1])) --e;
        std::string_view t = s.substr(b, e - b);
        bool neg = false;
        size_t i = 0;
        if (i < t.size() && (t[i] == '+' || t[i] == '-')) { neg = t[i] == '-'; ++i; }
        std::string_view r = t.substr(i);
        auto ieq = [](std::string_view a, const char *w) {
            size_t n = std::char_traits<char>::length(w);
            if (a.size() != n) return false;
            for (size_t k = 0; k < n; ++k) if ((a[k] | 0x20) != w[k]) return false;
            return true;
        };
        if (ieq(r, "inf") || ieq(r, "infinity")) { out = neg ? -INFINITY : INFINITY; return 1; }
        if (ieq(r, "nan")) { out = neg ? -NAN : NAN; return 1; }
        std::string clean;
        clean.reserve(r.size() + 1);
        if (neg) clean.push_back('-');
        size_t k = 0;
        // (a run of digits starting at k, single underscores between them)
        auto digits = [&](bool) {
            size_t start = k;
            while (k < r.size()) {
                if (r[k] >= '0' && r[k] <= '9') { clean.push_back(r[k]); ++k; }
                else if (r[k] == '_' && k + 1 < r.size() && r[k + 1] >= '0' && r[k + 1] <= '9' && k > start) { ++k; }
                else break;
            }
            return true;
        };
        bool int_part = k < r.size() && r[k] >= '0' && r[k] <= '9';
        if (int_part) digits(true);
        bool frac = false;
        if (k < r.size() && r[k] == '.') {
            clean.push_back('.');
            ++k;
            frac = k < r.size() && r[k] >= '0' && r[k] <= '9';
            if (frac) digits(true);
        }
        if (!int_part && !frac) return 0;
        if (k < r.size() && (r[k] == 'e' || r[k] == 'E')) {
            clean.push_back('e');
            ++k;
            if (k < r.size() && (r[k] == '+' || r[k] == '-')) { clean.push_back(r[k]); ++k; }
            if (!(k < r.size() && r[k] >= '0' && r[k] <= '9')) return 0;
            digits(true);
        }
        if (k != r.size()) return 0;
        // (strtod: correctly rounded; an overflow gives inf and an underflow 0, as CPython's)
        out = std::strtod(clean.c_str(), nullptr);
        return 1;
    }

}  // namespace builtin::pyfmt

#endif
