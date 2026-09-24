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
#include <regex>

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

    // ---------------------------------------------------------------
    // Boxing helpers used by the top-level entry function's Python
    // fallback: if a compiled UDF hits an error with no enclosing
    // try/except, we box its original arguments back to py::object and
    // re-run the uncompiled Python function instead of returning
    // garbage. Only argument/return types covered here can use the
    // fallback (see CPPBackend.can_box_type/can_unbox_type on the
    // Python side) - currently scalars, strings, py::object itself, and
    // lists/dicts of any of those, recursively. Arrays, tables/columns
    // and records aren't covered yet.
    // ---------------------------------------------------------------
    inline py::object to_py(int64_t v) { return py::int_(v); }
    inline py::object to_py(int32_t v) { return py::int_(v); }
    inline py::object to_py(int16_t v) { return py::int_(v); }
    inline py::object to_py(int8_t v) { return py::int_(v); }
    inline py::object to_py(bool v) { return py::bool_(v); }
    inline py::object to_py(float v) { return py::float_(v); }
    inline py::object to_py(double v) { return py::float_(v); }
    inline py::object to_py(const std::string& v) { return py::str(v); }
    inline py::object to_py(const py::object& v) { return v; }

    template<class T>
    inline py::object to_py(const std::shared_ptr<std::vector<T>>& v) {
        py::list l;
        for (const auto& el : *v) {
            l.append(to_py(el));
        }
        return l;
    }

    template<class K, class V>
    inline py::object to_py(const std::shared_ptr<std::unordered_map<K, V>>& v) {
        py::dict d;
        for (const auto& kv : *v) {
            d[to_py(kv.first)] = to_py(kv.second);
        }
        return d;
    }

    template<class X>
    inline std::string float_to_string(X arg) {
        std::stringstream ss;
        ss << std::fixed << std::setprecision(6) << arg;
        auto result = ss.str();
        result.erase(result.find_last_not_of('0') + 1, std::string::npos);
        if (result.back() == '.') {
            result.push_back('0');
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

    inline std::shared_ptr<std::vector<std::string>> json_loads_list_str(const std::string& s) {
        // nlohmann::json::parse throws internally; that's a third-party API
        // we can't change, so we contain it right here with a local
        // try/catch and translate it into our own sticky error code. No
        // exception ever escapes this function.
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            hipy_set_error(ErrorCode::JsonParseError, "json.loads: malformed JSON");
            return std::make_shared<std::vector<std::string>>();
        }
        if (!parsed.is_array()) {
            hipy_set_error(ErrorCode::JsonTypeError, "json.loads: expected a JSON array, got a different JSON type");
            return std::make_shared<std::vector<std::string>>();
        }
        auto result = std::make_shared<std::vector<std::string>>();
        result->reserve(parsed.size());
        for (const auto& element : parsed) {
            if (!element.is_string()) {
                hipy_set_error(ErrorCode::JsonTypeError, "json.loads: expected every array element to be a JSON string");
                return std::make_shared<std::vector<std::string>>();
            }
            result->push_back(element.get<std::string>());
        }
        return result;
    }

    // Specialized json.dumps: takes list[str] and serializes it to a JSON
    // array string, with standard JSON string escaping (quotes, backslashes,
    // control characters, etc.) handled by nlohmann::json.
    inline std::string json_dumps_list_str(const std::shared_ptr<std::vector<std::string>>& list) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& s : *list) {
            arr.push_back(s);
        }
        return arr.dump();
    }

    // Specialized json.loads: like json_loads_list_str above, but for a
    // flat JSON *object* whose values are all strings -- e.g.
    // {"a": "b", "c": "d"} -- rather than an array. Same rationale: a
    // static dict[str,str] type is all HiPy can give this without a much
    // larger variant/union-typing effort, so this rejects (sets an error)
    // anything that isn't shaped that way, same as the list[str] version.
    inline std::shared_ptr<std::unordered_map<std::string, std::string>> json_loads_dict_str_str(const std::string& s) {
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(s);
        } catch (const nlohmann::json::parse_error&) {
            hipy_set_error(ErrorCode::JsonParseError, "json.loads: malformed JSON");
            return std::make_shared<std::unordered_map<std::string, std::string>>();
        }
        if (!parsed.is_object()) {
            hipy_set_error(ErrorCode::JsonTypeError, "json.loads: expected a JSON object, got a different JSON type");
            return std::make_shared<std::unordered_map<std::string, std::string>>();
        }
        auto result = std::make_shared<std::unordered_map<std::string, std::string>>();
        for (auto& [key, value] : parsed.items()) {
            if (!value.is_string()) {
                hipy_set_error(ErrorCode::JsonTypeError, "json.loads: expected every object value to be a JSON string");
                return std::make_shared<std::unordered_map<std::string, std::string>>();
            }
            (*result)[key] = value.get<std::string>();
        }
        return result;
    }

    namespace string {
        inline std::string strip(const std::string& arg) {
            return std::string(trim(arg));
        }
        inline std::string rstrip(const std::string& arg) {
            return std::string(rtrim(arg));
        }


        inline std::shared_ptr<std::vector<std::string>> split(const std::string& s, const std::string& pattern,int64_t maxsplit) {
            std::vector<std::string> result;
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
            return std::make_shared<std::vector<std::string>>(std::move(result));
        }

        // Mirrors Python's str.split() with no separator: split on runs of
        // whitespace, discarding leading/trailing whitespace and producing
        // no empty tokens (unlike split(' ', ...), which does).
        inline std::shared_ptr<std::vector<std::string>> split_whitespace(const std::string& s, int64_t maxsplit) {
            std::vector<std::string> result;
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
            return std::make_shared<std::vector<std::string>>(std::move(result));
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

        // Hardcoded specialization for extractprojectid's
        // re.findall(r"(?<!\d)[0-9]{6}(?!\d)", s)[0]: finds the first run
        // of exactly `n` consecutive digits that isn't itself adjacent to
        // more digits on either side. Implemented directly rather than
        // through the `re` module because std::regex's ECMAScript grammar
        // doesn't support lookbehind, which this pattern needs.
        inline std::string find_isolated_digit_run(const std::string& s, int64_t n) {
            size_t len = s.size();
            for (size_t i = 0; i < len; ) {
                if (!std::isdigit((unsigned char) s[i])) {
                    i++;
                    continue;
                }
                size_t start = i;
                while (i < len && std::isdigit((unsigned char) s[i])) i++;
                size_t run_len = i - start;
                if ((int64_t) run_len == n) {
                    return s.substr(start, run_len);
                }
                // else: this run (of some other length) is entirely
                // skipped, same as the lookbehind/lookahead would do --
                // none of its digits can start a fresh isolated run.
            }
            hipy_set_error(ErrorCode::IndexOutOfBounds, "no isolated digit run found");
            return std::string();
        }

        // ---------------------------------------------------------------
        // Bounded `re` module support. See hipy/lib/re.py for exactly
        // what's covered. The regex object passed in is a function-local
        // `static const std::regex` at the call site (compiled once, on
        // first use), constructed by the generated code with ECMAScript
        // (std::regex's default) grammar -- no lookahead/lookbehind.
        // ---------------------------------------------------------------
        inline std::shared_ptr<std::vector<std::string>> re_findall_group1(const std::string& s, const std::regex& re) {
            std::vector<std::string> result;
            for (auto it = std::sregex_iterator(s.begin(), s.end(), re); it != std::sregex_iterator(); ++it) {
                const auto& m = *it;
                if (m.size() > 1) {
                    result.push_back(m[1].str());
                } else {
                    result.push_back(m[0].str());
                }
            }
            return std::make_shared<std::vector<std::string>>(std::move(result));
        }

        inline bool re_test(const std::string& s, const std::regex& re) {
            return std::regex_search(s, re);
        }

        inline int64_t re_match_group1_start(const std::string& s, int64_t pos, const std::regex& re) {
            if (pos < 0 || (size_t) pos > s.size()) {
                return -1;
            }
            std::smatch m;
            auto begin = s.cbegin() + pos;
            if (std::regex_search(begin, s.cend(), m, re, std::regex_constants::match_continuous)) {
                if (m.size() > 1 && m[1].matched) {
                    return pos + std::distance(begin, m[1].first);
                }
                return -1;  // matched, but the pattern has no group 1
            }
            return -1;
        }

        inline std::string re_sub_group1(const std::string& s, const std::regex& re, const std::string& ecma_fmt) {
            return std::regex_replace(s, re, ecma_fmt);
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
                hipy_set_error(ErrorCode::IndexOutOfBounds, "string index out of range");
                return std::string();
            }
            return std::string(1, s[static_cast<size_t>(pos)]);
        }

        // Replaces the inline `std::stoll` previously emitted directly by
        // the code generator for "scalar.int.from_string". std::stoll
        // throws std::invalid_argument / std::out_of_range internally;
        // contained here with a local try/catch so nothing escapes.
        inline int64_t int_from_string(const std::string& s) {
            try {
                size_t consumed = 0;
                int64_t v = std::stoll(s, &consumed);
                if (consumed != s.size()) {
                    hipy_set_error(ErrorCode::ValueError, "invalid literal for int(): '" + s + "'");
                    return 0;
                }
                return v;
            } catch (const std::invalid_argument&) {
                hipy_set_error(ErrorCode::ValueError, "invalid literal for int(): '" + s + "'");
                return 0;
            } catch (const std::out_of_range&) {
                hipy_set_error(ErrorCode::ValueError, "int() literal out of range: '" + s + "'");
                return 0;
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
    std::shared_ptr<std::vector<std::string>> read_file_to_lines(const std::string& filename) {
        // Open the file
        std::ifstream file(filename);

        // Check if the file is opened successfully
        if (!file.is_open()) {
            std::cerr << "Error opening file: " << filename << std::endl;
            return nullptr;
        }

        // Create a vector to store lines
        auto lines = std::make_shared<std::vector<std::string>>();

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
