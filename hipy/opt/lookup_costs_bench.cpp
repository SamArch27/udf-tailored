// The per-lookup costs structure_specialization's hot-tier cost model needs, measured once per
// machine on the real table code (builtin::phf) -- see lookup_costs.py. Prints one JSON object:
//   hot_simd[bits]    ns per key: the batched lookups' hot-tier test (filter_join_lookup step 2:
//                     pack, multiply, shift, gather from a 2^bits-slot PackedTable, compare), 8 keys at a time
//   hot_scalar[bits]  ns per key: PackedTable::index, one key at a time (Tiered::find's first probe)
//   hashed_scalar[bits] ns per key: HashedTable::index (keys of 8..16 bytes), one key at a time
//   hashset[n]        ns per key: HashSetTable::count of an n-key table (the table behind a hot tier),
//                     a hit, keys of 2..12 bytes taken from a text buffer in their order there
//                     (filter_join_lookup step 3)
#define PY_ENABLED 0
#define ARROW_ENABLED 0
#define NUMPY_ENABLED 0
#include "builtin.h"
#include <chrono>
#include <cstdio>
#include <random>

namespace phf = builtin::phf;
static std::mt19937_64 rng(0x5EED);
static volatile uint64_t sink;

template <class F>
static double best_ns(size_t per_round, F f) {
    double best = 1e18;
    for (int t = 0; t < 9; t++) {
        auto t0 = std::chrono::steady_clock::now();
        sink = sink + f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / per_round);
    }
    return best;
}

static std::string random_word(size_t lo, size_t hi) {
    std::string w(lo + rng() % (hi - lo + 1), 'a');
    for (char& c : w) c = static_cast<char>('a' + rng() % 26);
    return w;
}

int main() {
    constexpr size_t N = 1 << 16;
    std::printf("{\"hot_simd\": {");
    // ---- the hot tier: a PackedTable of 2^bits slots, half of the probes hits ----
    for (unsigned bits = 3; bits <= 15; bits++) {
        const size_t slots = size_t(1) << bits;
        std::vector<uint64_t> table(slots, ~0ULL), probes(N), lens(N);
        const uint64_t mul = rng() | 1;
        for (size_t i = 0; i < N; i++) {
            const std::string w = random_word(1, 7);
            const uint64_t k = phf::pack7(w);
            probes[i] = k & ((1ULL << 56) - 1);
            lens[i] = w.size();
            if (i % 2 == 0) table[(k * mul) >> (64 - bits)] = k;
        }
        phf::PackedTable<bool> pt{table.data(), nullptr, mul, 64 - bits, 7};
#if defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
        const double simd = best_ns(N, [&] {
            uint64_t hits = 0;
            for (size_t b = 0; b < N; b += 8) {
                const __m512i v = _mm512_loadu_si512(probes.data() + b);
                const __m512i vln = _mm512_loadu_si512(lens.data() + b);
                const __mmask8 ok = _mm512_cmple_epu64_mask(vln, _mm512_set1_epi64(static_cast<long long>(pt.maxlen)));
                const __m512i K = _mm512_or_si512(v, _mm512_slli_epi64(vln, 56));
                const __m512i slot = _mm512_srl_epi64(_mm512_mullo_epi64(K, _mm512_set1_epi64(static_cast<long long>(pt.mul))),
                                                      _mm_cvtsi32_si128(static_cast<int>(pt.shift)));
                const unsigned h = _mm512_mask_cmpeq_epi64_mask(ok, _mm512_mask_i64gather_epi64(_mm512_set1_epi64(-1), ok, slot,
                                                                reinterpret_cast<const long long*>(pt.keys), 8), K);
                hits += static_cast<unsigned>(__builtin_popcount(h));
            }
            return hits;
        });
#else
        const double simd = -1;
#endif
        std::printf("%s\"%u\": %.3f", bits == 3 ? "" : ", ", bits, simd);
        static std::vector<std::pair<unsigned, double>> scalar;
        std::vector<std::string> words(N);
        for (size_t i = 0; i < N; i++) { uint64_t k = probes[i]; words[i].assign(reinterpret_cast<const char*>(&k), lens[i]); }
        scalar.emplace_back(bits, best_ns(N, [&] { uint64_t h = 0; for (const auto& w : words) h += pt.index(w) >= 0; return h; }));
        // the same table over keys longer than 7 bytes (HashedTable: hash, multiply, compare the
        // stored hash, then the key), half of the probes hits
        static std::vector<std::pair<unsigned, double>> hashed;
        {
            std::vector<std::string> lwords(N);
            std::vector<uint64_t> hs(slots, 0);
            std::vector<std::string_view> ks(slots);
            for (size_t i = 0; i < N; i++) {
                lwords[i] = random_word(8, 16);
                const uint64_t h = phf::hash_bytes(lwords[i]);
                if (i % 2 == 0) { const size_t j = (h * mul) >> (64 - bits); hs[j] = h; ks[j] = lwords[i]; }
            }
            phf::HashedTable<bool> ht{hs.data(), ks.data(), nullptr, mul, 64 - bits, 16};
            hashed.emplace_back(bits, best_ns(N, [&] { uint64_t h = 0; for (const auto& w : lwords) h += ht.index(w) >= 0; return h; }));
        }
        if (bits == 15) {
            std::printf("}, \"hot_scalar\": {");
            for (size_t i = 0; i < scalar.size(); i++) std::printf("%s\"%u\": %.3f", i ? ", " : "", scalar[i].first, scalar[i].second);
            std::printf("}, \"hashed_scalar\": {");
            for (size_t i = 0; i < hashed.size(); i++) std::printf("%s\"%u\": %.3f", i ? ", " : "", hashed[i].first, hashed[i].second);
        }
    }
    // ---- the main table: a hash set (HashSetTable) of n keys, every probe a hit ----
    std::printf("}, \"hashset\": {");
    bool first = true;
    for (size_t n : {16, 64, 256, 1024, 4096, 16384, 65536}) {
        std::vector<std::string> store(n);
        for (auto& k : store) k = random_word(2, 12);
        std::vector<std::string_view> views(store.begin(), store.end());
        const phf::HashSetTable<bool> ht(views.data(), n, nullptr);
        // the probes: copies in one text buffer, in random order (as the pieces of split texts)
        std::string text;
        std::vector<std::pair<uint32_t, uint32_t>> pos(N);
        for (size_t i = 0; i < N; i++) {
            const std::string& w = store[rng() % n];
            pos[i] = {static_cast<uint32_t>(text.size()), static_cast<uint32_t>(w.size())};
            text += w; text += ' ';
        }
        text.append(16, '\0');
        const double ns = best_ns(N, [&] {
            uint64_t h = 0;
            for (auto [a, l] : pos) h += ht.count(std::string_view(text.data() + a, l));
            return h;
        });
        std::printf("%s\"%zu\": %.3f", first ? "" : ", ", n, ns);
        first = false;
    }
    std::printf("}}\n");
}
