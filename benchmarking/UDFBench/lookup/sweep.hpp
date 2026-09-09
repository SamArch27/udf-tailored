#pragma once
#include "duckdb.hpp"
#include "candidates.hpp"
#include "constants.hpp"
#include "frozen.hpp"
#include <random>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

// A synthetic sweep.  The two real workloads are two points in a space and they
// disagree about which structure wins; this walks the space -- key count x key
// length x hit rate -- through the same registration and timing path, so
// "it depends on the workload" has numbers under it.
//
// The key sets come from bin/constants.hpp, generated at build time, because
// frozen builds its table during constant evaluation and cannot be handed keys
// that only exist once the benchmark is running.  The probes are drawn here.
//
// Each cell gets its own in-memory database: the real one is read-only, and a
// fresh catalog also retires the previous cell's UDFs, which hold references
// into structures that die with the cell.
namespace bench {

inline const size_t SWEEP_ROWS = 400000;

// Column order of the report.  A cell that cannot offer a structure prints "-".
inline const char* const SWEEP_COLUMNS[] = {
    "unordered_map<string_view>", "sorted array + binary search",
    "binary search, 8-byte prefix key", "flat hash (bytes)",
    "bloom + flat hash (bytes)", "256-way trie",
    "frozen (compile-time perfect hash)", "bloom + frozen"};
inline const char* const SWEEP_HEADERS[] = {"view", "sorted", "prefix", "flat", "bloom",
                                            "trie", "frozen", "b+frz"};
inline constexpr size_t SWEEP_NCOL = sizeof(SWEEP_COLUMNS) / sizeof(*SWEEP_COLUMNS);

template <class TimeQuery>
void run_sweep(TimeQuery time_query) {
    const double hit_rates[] = {0.05, 0.50, 0.95};

    printf("\nsweep -- synthetic key sets, %zu probes each, SELECT udf(w) FROM probes\n", SWEEP_ROWS);
    printf("%-4s %6s %5s %10s", "len", "keys", "hit", "base ns/row");
    for (auto header : SWEEP_HEADERS) printf(" %7s", header);
    printf("   (x vs unordered_map<string>, * = fastest)\n");

    std::vector<size_t> wins(SWEEP_NCOL + 1, 0);   // last slot: the baseline won
    size_t cells = 0;
    std::mt19937 rng(1);

    constants::for_each_sweep_set([&](size_t length, size_t count, const auto& entries,
                                      const auto& frozen_source) {
        using FrozenMap = std::decay_t<decltype(frozen_source)>;
        auto keys = constants::keys_of(entries);
        std::unordered_set<std::string> key_set_lookup(keys.begin(), keys.end());

        lookup::KeySet key_set;
        key_set.build(keys);
        Candidates candidates(key_set);
        lookup::Frozen<FrozenMap> frozen_map;
        lookup::BloomFrozen<FrozenMap> bloom_frozen;
        frozen_map.build(key_set, frozen_source);
        bloom_frozen.build(key_set, frozen_source);

        std::uniform_int_distribution<int> letter(0, 25);
        std::uniform_int_distribution<size_t> pick(0, count - 1);
        std::uniform_real_distribution<double> coin(0, 1);
        auto word = [&] {
            std::string s(length, ' ');
            for (auto& c : s) c = static_cast<char>('a' + letter(rng));
            return s;
        };

        for (double hit : hit_rates) {
            std::vector<std::string> probes;
            probes.reserve(SWEEP_ROWS);
            for (size_t i = 0; i < SWEEP_ROWS; ++i) {
                if (coin(rng) < hit) probes.push_back(keys[pick(rng)]);
                else { std::string s; do { s = word(); } while (key_set_lookup.count(s)); probes.push_back(std::move(s)); }
            }

            duckdb::DuckDB database(nullptr);
            duckdb::Connection con(database);
            con.Query("SET threads = 1");
            con.Query("CREATE TABLE probes(w VARCHAR NOT NULL)");
            {
                duckdb::Appender appender(con, "probes");
                for (const auto& s : probes) {
                    appender.BeginRow();
                    appender.Append<duckdb::string_t>(duckdb::string_t(s.data(), static_cast<uint32_t>(s.size())));
                    appender.EndRow();
                }
                appender.Close();
            }

            double baseline_ms = 0, best_ms = 0;
            size_t best_column = SWEEP_NCOL, variant = 0;
            std::vector<double> speedup(SWEEP_NCOL, 0);
            auto measure = [&](const char* label, const auto& table) {
                std::string name = "lk_" + std::to_string(variant++);
                using namespace duckdb;
                con.CreateVectorizedFunction(name, {LogicalType::VARCHAR}, LogicalType::BOOLEAN,
                    [&table](DataChunk& args, ExpressionState&, Vector& result) {
                        UnaryExecutor::Execute<string_t, bool>(args.data[0], result, args.size(),
                            [&](string_t probe) { return table.find(probe.GetData(), probe.GetSize()) >= 0; });
                    });
                uint64_t rows = 0;
                double ms = time_query(con, "SELECT " + name + "(w) FROM probes", rows);
                if (baseline_ms == 0) { baseline_ms = best_ms = ms; return; }   // the baseline itself
                for (size_t i = 0; i < SWEEP_NCOL; ++i)
                    if (std::string(label) == SWEEP_COLUMNS[i]) {
                        speedup[i] = baseline_ms / ms;
                        if (ms < best_ms) { best_ms = ms; best_column = i; }
                    }
            };

            candidates.each(measure);
            measure("frozen (compile-time perfect hash)", frozen_map);
            measure("bloom + frozen", bloom_frozen);
            wins[best_column]++;
            cells++;

            printf("%-4zu %6zu %4.0f%% %10.2f", length, count, hit * 100, baseline_ms * 1e6 / SWEEP_ROWS);
            for (size_t i = 0; i < SWEEP_NCOL; ++i) {
                if (speedup[i] == 0) printf(" %7s", "-");
                else printf(" %6.2f%c", speedup[i], best_column == i ? '*' : ' ');
            }
            printf("\n");
            fflush(stdout);
        }
    });

    printf("\nfastest in how many of the %zu cells: ", cells);
    for (size_t i = 0; i < SWEEP_NCOL; ++i) if (wins[i]) printf("%s %zu  ", SWEEP_HEADERS[i], wins[i]);
    if (wins[SWEEP_NCOL]) printf("unordered_map<string> %zu", wins[SWEEP_NCOL]);
    printf("\n");
}

} // namespace bench
