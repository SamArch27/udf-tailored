#pragma once
#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

// Hand-fused version of the compiled `clean` UDF (see clean_generated.h).
//
// Unfused pipeline (what HiPy generates): json.loads -> [lower(name) for name]
// -> [removeshortwords(name) for name] -> [sortname(name) for name] -> sorted
// -> json.dumps. Each list comprehension rebuilds the whole outer list, and
// removeshortwords/sortname each independently split(' ')+join(' ') the same
// name, so a single name round-trips through split/join twice.
//
// Fused: one pass per name that lowercases, splits on ' ', and drops words
// with length <= 2 all in the same scan (no separate lower-string alloc, no
// separate split-list alloc, no separate filtered-list alloc), then a single
// sort + join produces the final per-name string directly -- no second
// split/join round trip. JSON parse/dump still goes through nlohmann::json,
// same as the unfused version, so only the list-processing stage differs.
inline std::string clean_vibed(const std::string &val) {
    std::vector<std::string> names;
    try {
        nlohmann::json parsed = nlohmann::json::parse(val);
        if (!parsed.is_array()) {
            return std::string("[]", 2);
        }
        names.reserve(parsed.size());
        for (const auto &element : parsed) {
            if (!element.is_string()) {
                return std::string("[]", 2);
            }
            names.push_back(element.get<std::string>());
        }
    } catch (...) {
        return std::string("[]", 2);
    }

    std::vector<std::string> cleaned;
    cleaned.reserve(names.size());
    for (const auto &name : names) {
        std::vector<std::string> words;
        std::string word;
        word.reserve(name.size());
        for (unsigned char c : name) {
            if (c == ' ') {
                if (word.size() > 2) {
                    words.push_back(std::move(word));
                }
                word.clear();
            } else {
                word.push_back((char) std::tolower(c));
            }
        }
        if (word.size() > 2) {
            words.push_back(std::move(word));
        }

        std::sort(words.begin(), words.end());

        std::string joined;
        for (size_t i = 0; i < words.size(); i++) {
            if (i) joined.push_back(' ');
            joined += words[i];
        }
        cleaned.push_back(std::move(joined));
    }

    std::sort(cleaned.begin(), cleaned.end());

    nlohmann::json arr = nlohmann::json::array();
    for (auto &s : cleaned) {
        arr.push_back(std::move(s));
    }
    return arr.dump();
}
