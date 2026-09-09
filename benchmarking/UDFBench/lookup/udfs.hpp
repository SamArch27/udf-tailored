#pragma once
#include "duckdb.hpp"
#include "constants.hpp"
#include "lookup.hpp"
#include <algorithm>
#include <cctype>

namespace bench {

template <class Lookup>
void register_currency(duckdb::Connection& con, const std::string& name,
                       const Lookup& table) {
    using namespace duckdb;
    con.CreateVectorizedFunction(name, {LogicalType::DOUBLE, LogicalType::VARCHAR},
        LogicalType::DOUBLE,
        [&table](DataChunk& args, ExpressionState&, Vector& result) {
            BinaryExecutor::Execute<double, string_t, double>(
                args.data[0], args.data[1], result, args.size(),
                [&](double amount, string_t currency) {
                    // The whole UDF: look the code up, divide, and return the
                    // Python function's 0.0 for a code that is not in the dict.
                    int32_t id = table.find(currency.GetData(), currency.GetSize());
                    return id < 0 ? 0.0 : amount / constants::rates[id];
                });
        });
}

// The Python UDF, expanded:
//   ' '.join([k for k in words.split(' ')
//             if k != '' and k[0].lower()+k[1:] not in _stopwords])
// One pass over the abstract, appending survivors straight into the output --
// no token list, no per-token substring objects.  Unlike Python, an empty
// abstract returns an empty string rather than NULL; a NULL abstract still
// returns NULL, which the executor handles.
template <class Lookup>
void register_stopwords(duckdb::Connection& con, const std::string& name,
                        const Lookup& table) {
    using namespace duckdb;
    con.CreateVectorizedFunction(name, {LogicalType::VARCHAR}, LogicalType::VARCHAR,
        [&table](DataChunk& args, ExpressionState&, Vector& result) {
            UnaryExecutor::Execute<string_t, string_t>(
                args.data[0], result, args.size(), [&](string_t input) {
                    std::string_view text(input.GetData(), input.GetSize());
                    std::string output, key;
                    output.reserve(text.size());
                    for (size_t start = 0; start < text.size();) {
                        size_t end = std::min(text.find(' ', start), text.size());
                        std::string_view token = text.substr(start, end - start);
                        start = end + 1;
                        if (token.empty()) continue;
                        // The lookup key is the token with its first character
                        // lowercased; the ORIGINAL token is what gets emitted.
                        key.assign(token);
                        key[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(key[0])));
                        if (table.find(key.data(), key.size()) >= 0) continue;
                        if (!output.empty()) output += ' ';
                        output.append(token);
                    }
                    return StringVector::AddString(result, output);
                });
        });
}

} // namespace bench
