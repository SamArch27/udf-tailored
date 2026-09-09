// Run full UDF variants inside DuckDB over the real database tables.
#include "duckdb.hpp"
#include "candidates.hpp"
#include "frozen.hpp"
#include "sweep.hpp"
#include "udfs.hpp"
#include <chrono>
#include <cstdio>
#include <stdexcept>

struct Options {
    std::string database = "../../../large.db";
    std::string workload = "all";
};

static auto query(duckdb::Connection& con, const std::string& sql) {
    auto result = con.Query(sql);
    if (result->HasError()) throw std::runtime_error(result->GetError());
    return result;
}

static std::string sql_for(const std::string& workload, const std::string& fn) {
    if (workload == "converttoeuro")
        return "SELECT " + fn + "(fundedamount, currency) FROM projects";
    return "SELECT " + fn + "(abstract) FROM artifact_abstracts";
}

// One warm-up, then one timed execution.  The warm-up matters: without it the
// first variant pays for the cold scan and every speedup after it is inflated.
// The result is streamed and dropped chunk by chunk -- the UDF output still
// crosses into this process, it just is not all held at once.
static double time_query(duckdb::Connection& con, const std::string& sql, uint64_t& rows) {
    auto statement = con.Prepare(sql);
    if (statement->HasError()) throw std::runtime_error(statement->GetError());
    duckdb::vector<duckdb::Value> parameters;
    double ms = 0;
    for (int round = 0; round < 2; ++round) {
        auto start = std::chrono::steady_clock::now();
        auto result = statement->Execute(parameters, true);
        if (result->HasError()) throw std::runtime_error(result->GetError());
        rows = 0;
        while (auto chunk = result->Fetch()) rows += chunk->size();
        auto end = std::chrono::steady_clock::now();
        if (rows == 0) throw std::runtime_error("query produced no rows");
        ms = std::chrono::duration<double, std::milli>(end - start).count();
    }
    return ms;
}

template <class FrozenMap>
static void run(duckdb::Connection& con, const std::string& workload,
                const FrozenMap& frozen_source) {
    lookup::KeySet keys;
    keys.build(workload == "converttoeuro" ? constants::currencies : constants::stopwords);
    bench::Candidates candidates(keys);
    double baseline_ms = 0;
    size_t variant = 0;
    printf("\n%s — DuckDB query execution, %zu keys\n", workload.c_str(), keys.raw.size());
    printf("query: %s\n", sql_for(workload, "udf").c_str());
    printf("%-42s %12s %10s %9s\n", "lookup inside UDF", "query ms", "ns/row", "speedup");

    auto measure = [&](const char* label, const auto& table) {
        std::string name = workload + "_" + std::to_string(variant++);
        if (workload == "converttoeuro") bench::register_currency(con, name, table);
        else bench::register_stopwords(con, name, table);
        uint64_t rows = 0;
        double ms = time_query(con, sql_for(workload, name), rows);
        if (baseline_ms == 0) {
            baseline_ms = ms;
            printf("input rows: %llu (including NULLs)\n", static_cast<unsigned long long>(rows));
        }
        printf("%-42s %12.2f %10.2f %8.2fx\n", label, ms, ms * 1e6 / rows, baseline_ms / ms);
        fflush(stdout);
    };

    candidates.each(measure);
    lookup::Frozen<FrozenMap> frozen_map;          frozen_map.build(keys, frozen_source);
    lookup::BloomFrozen<FrozenMap> bloom_frozen;   bloom_frozen.build(keys, frozen_source);
    measure("frozen (compile-time perfect hash)", frozen_map);
    measure("bloom + frozen", bloom_frozen);
}

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help") {
                puts("usage: bin/lookup [--db PATH]"
                     " [--workload all|converttoeuro|filterstopwords|sweep]");
                return 0;
            }
            if (i + 1 == argc) throw std::invalid_argument("missing value for " + arg);
            std::string value = argv[++i];
            if (arg == "--db") options.database = value;
            else if (arg == "--workload") options.workload = value;
            else throw std::invalid_argument("unknown option: " + arg);
        }
        if (options.workload != "all" && options.workload != "converttoeuro" &&
            options.workload != "filterstopwords" && options.workload != "sweep")
            throw std::invalid_argument("unknown workload: " + options.workload);

        duckdb::DBConfig config;
        config.options.access_mode = duckdb::AccessMode::READ_ONLY;
        duckdb::DuckDB database(options.database, &config);
        duckdb::Connection con(database);
        query(con, "SET threads = 1");
        printf("DuckDB %s; database %s; 1 thread; one warm-up then one timed run\n",
               duckdb::DuckDB::LibraryVersion(), options.database.c_str());
        if (options.workload == "all" || options.workload == "converttoeuro")
            run(con, "converttoeuro", constants::currency_frozen);
        if (options.workload == "all" || options.workload == "filterstopwords")
            run(con, "filterstopwords", constants::stopword_frozen);
        if (options.workload == "all" || options.workload == "sweep")
            bench::run_sweep(time_query);
    } catch (const std::exception& error) {
        fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
