#pragma once
#include "lookup.hpp"

namespace bench {

// The structures that can be built from a key set at run time, for both DuckDB
// UDF workloads and for the sweep.  Templated callbacks let each lookup inline
// into its registered UDF.
//
// frozen is not here: its table is built by the compiler, so the caller adds
// those rows from the constants generated for its own workload.
struct Candidates {
    lookup::StdHash        std_hash;
    lookup::StdHashView    std_view;
    lookup::FlatHash<lookup::BytesRep>   flat_b;
    lookup::BloomFlat<lookup::BytesRep>  bloom_b;
    lookup::SortedArray    sorted;
    lookup::SortedPrefix   sorted_pfx;
    lookup::Trie           trie;

    explicit Candidates(const lookup::KeySet& ks, size_t trie_budget = 64u << 20) {
        std_hash.build(ks);
        std_view.build(ks);
        flat_b.build(ks);
        bloom_b.build(ks);
        sorted.build(ks);
        sorted_pfx.build(ks);
        trie.build(ks, trie_budget);
    }

    template <class F>
    void each(F add) const {
        add("unordered_map<string> (C++ baseline)", std_hash);
        add("unordered_map<string_view>", std_view);
        add("sorted array + binary search", sorted);
        add("binary search, 8-byte prefix key", sorted_pfx);
        add("flat hash (bytes)", flat_b);
        add("bloom + flat hash (bytes)", bloom_b);
        if (trie.ok)   add("256-way trie", trie);
    }
};

} // namespace bench
