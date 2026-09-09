// =====================================================================
// lookup.hpp -- generic set/map lookup structures for the UDF pass.
//
// A Python UDF that closes over a constant `dict` or `set` fixes the physical
// structure to one hash table.  Lifting the UDF into the query IR makes that a
// CHOICE.  This header is the menu.
//
// Nothing here knows about any particular UDF.  Every structure is built from a
// KeySet -- the constant literal, whatever it holds -- and every structure
// exposes the same probe:
//
//     int32_t find(const char* p, size_t n) const;   // key index, or -1
//
// Values live in a caller-owned array indexed by that result, so set membership
// (find(..) >= 0) and map lookup (vals[find(..)]) are the same structure --
// filterstopwords and converttoeuro differ only in the UDF around them.
//
// Every structure reads ONLY the n bytes it is given.  An earlier version had
// three more -- a fixed-width hash, a packed-scalar key and a derived direct
// index -- which were 2-4x faster because they issued one unconditional 8-byte
// load instead of a length-driven loop.  They are gone: that load requires 8
// readable bytes past every probe, which obliges the UDF to pad every key it
// builds, and that is work the Python UDF being modelled does not do.
// =====================================================================
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <algorithm>
#include <unordered_map>

namespace lookup {

// ------------------------------------------------------------- hashing ---
// General-purpose string hash: 8 bytes per round, loops on length.
inline uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xff51afd7ed558ccdull);
    while (n >= 8) { uint64_t k; memcpy(&k, p, 8);
        h = (h ^ k) * 0xC2B2AE3D27D4EB4Full; h ^= h >> 29; p += 8; n -= 8; }
    if (n) { uint64_t k = 0; memcpy(&k, p, n);
        h = (h ^ k) * 0xC2B2AE3D27D4EB4Full; h ^= h >> 31; }
    return h;
}

// Order-preserving 8-byte prefix: a big-endian truncation, so an integer
// compare reproduces memcmp order on the prefix.
inline uint64_t prefix_key(const char* p, size_t n) {
    uint64_t k = 0; size_t m = n < 8 ? n : 8;
    for (size_t i = 0; i < m; i++) k |= (uint64_t)(uint8_t)p[i] << (56 - 8 * i);
    return k;
}

// --------------------------------------------------------------- keys ---
// The constant literal, as every structure sees it.  `key` views into `raw`,
// so neither may outlive the KeySet.
struct KeySet {
    std::vector<std::string>      raw;    // index i == value index i
    std::vector<std::string_view> key;    // views into raw
    size_t trie_bytes = 0;                // EXACT 256-way trie footprint

    void build(std::vector<std::string> ks) {
        raw = std::move(ks);
        key.clear(); key.reserve(raw.size());
        for (auto& k : raw) key.emplace_back(k);
        measure_trie();
    }

    size_t size() const { return raw.size(); }

    // The exact 256-way trie footprint, as a function of the literal alone, so
    // Trie::build can refuse a key set that would not fit its budget.
    void measure_trie() {
        std::vector<std::string_view> pre;
        for (auto& k : key) for (size_t d = 1; d <= k.size(); d++) pre.emplace_back(k.data(), d);
        std::sort(pre.begin(), pre.end());
        pre.erase(std::unique(pre.begin(), pre.end()), pre.end());
        trie_bytes = (pre.size() + 1) * 256 * sizeof(int32_t);
    }
};

// ---------------------------------------------------- key representation ---
// How the key is REPRESENTED inside a structure is a separate axis from which
// structure it is, and it was worth more than most structural choices.  Only
// the byte representation is left -- hash the bytes, verify with memcmp -- so
// the axis has one point on it; the parameter stays because it is the seam the
// cheaper representations plugged into.

struct BytesRep {
    static constexpr const char* label = "bytes";
    struct Stored { std::string_view k; };
    static Stored store(std::string_view k) { return {k}; }
    static inline uint64_t hash(const char* p, size_t n) { return hash_bytes(p, n); }
    static inline bool eq(const Stored& s, const char* p, size_t n) {
        return s.k == std::string_view(p, n);
    }
};

// ------------------------------------------------------------ structures ---
// (1) C++ owning-string hash table baseline.
struct StdHash {
    std::unordered_map<std::string, int32_t> m;
    void build(const KeySet& ks) { for (size_t i = 0; i < ks.size(); i++) m[ks.raw[i]] = (int32_t)i; }
    inline int32_t find(const char* p, size_t n) const {
        auto it = m.find(std::string(p, n)); return it == m.end() ? -1 : it->second;
    }
};

// (2) Same container without the per-probe std::string: separates the cost of
//     the container from the cost of copying the key into it.
struct StdHashView {
    std::unordered_map<std::string_view, int32_t> m;
    void build(const KeySet& ks) { for (size_t i = 0; i < ks.size(); i++) m[ks.key[i]] = (int32_t)i; }
    inline int32_t find(const char* p, size_t n) const {
        auto it = m.find(std::string_view(p, n)); return it == m.end() ? -1 : it->second;
    }
};

// (3) Open addressing, linear probing, power-of-two mask, one flat array --
//     no prime modulus, no node chasing.  Generic over the key rep.
template <class Rep>
struct FlatHash {
    struct Slot { typename Rep::Stored k; int32_t v; };
    std::vector<Slot> t; size_t mask = 0;
    void build(const KeySet& ks) {
        size_t cap = 1; while (cap < ks.size() * 2) cap <<= 1;
        t.assign(cap, Slot{{}, -1}); mask = cap - 1;
        for (size_t i = 0; i < ks.size(); i++) {
            size_t h = Rep::hash(ks.key[i].data(), ks.key[i].size()) & mask;
            while (t[h].v >= 0) h = (h + 1) & mask;
            t[h] = Slot{Rep::store(ks.key[i]), (int32_t)i};
        }
    }
    inline int32_t find(const char* p, size_t n) const {
        size_t h = Rep::hash(p, n) & mask;
        while (t[h].v >= 0) { if (Rep::eq(t[h].k, p, n)) return t[h].v; h = (h + 1) & mask; }
        return -1;
    }
};

// (4) Bloom prefilter in front of the flat table.  ONE hash produces both the
//     filter's bit positions and the table's slot, so a probe that passes the
//     filter pays nothing extra.  (That sharing is why a bloom in front of a
//     perfect hash is a worse deal: a PMH insists on its own hash function,
//     so every surviving probe hashes the key twice, serially.)  Pure
//     overhead when misses are rare or the table already sits in cache.
template <class Rep>
struct BloomFlat {
    FlatHash<Rep> inner;
    std::vector<uint64_t> bits; size_t nbits = 0;
    void build(const KeySet& ks) {
        inner.build(ks);
        nbits = 64; while (nbits < ks.size() * 16) nbits <<= 1;
        bits.assign(nbits / 64, 0);
        for (size_t i = 0; i < ks.size(); i++) {
            uint64_t h = Rep::hash(ks.key[i].data(), ks.key[i].size());
            size_t a = h & (nbits - 1), b = (h >> 32) & (nbits - 1);
            bits[a >> 6] |= 1ull << (a & 63); bits[b >> 6] |= 1ull << (b & 63);
        }
    }
    inline int32_t find(const char* p, size_t n) const {
        uint64_t h = Rep::hash(p, n);
        size_t a = h & (nbits - 1), b = (h >> 32) & (nbits - 1);
        if (!(((bits[a >> 6] >> (a & 63)) & 1) && ((bits[b >> 6] >> (b & 63)) & 1))) return -1;
        size_t s = h & inner.mask;
        while (inner.t[s].v >= 0) { if (Rep::eq(inner.t[s].k, p, n)) return inner.t[s].v; s = (s + 1) & inner.mask; }
        return -1;
    }
};

// (5) 256-way array trie: the only structure that never hashes.  Its cost is
//     how far a probe gets before failing, which is the right shape whenever
//     misses are common or keys are long.  It costs (total key bytes) x 1 KB,
//     so whether it wins is a cache-residency question, not an N question.
struct Trie {
    std::vector<int32_t> next;    // node*256 + byte -> node, 0 = none
    std::vector<int32_t> term;    // node -> key index, or -1
    bool ok = false;
    void build(const KeySet& ks, size_t budget) {
        ok = ks.trie_bytes <= budget; if (!ok) return;
        next.assign(256, 0); term.assign(1, -1);
        for (size_t i = 0; i < ks.size(); i++) {
            int32_t n = 0;
            for (unsigned char c : ks.raw[i]) {
                size_t s = (size_t)n * 256 + c; int32_t ch = next[s];
                if (!ch) { ch = (int32_t)term.size(); next.resize(next.size() + 256, 0);
                           term.push_back(-1); next[s] = ch; }
                n = ch;
            }
            term[n] = (int32_t)i;
        }
    }
    inline int32_t find(const char* p, size_t n) const {
        int32_t s = 0;
        for (size_t i = 0; i < n; i++) { s = next[(size_t)s * 256 + (uint8_t)p[i]]; if (!s) return -1; }
        return term[s];
    }
};

// (6) Sorted array + binary search over the byte keys.  Kept as the control
//     it is: log n DEPENDENT loads, each a pointer chase plus a branchy
//     compare.  It does not win a single cell of the sweep, which is exactly
//     why it is worth keeping visible.
struct SortedArray {
    std::vector<std::pair<std::string_view, int32_t>> a;
    void build(const KeySet& ks) {
        for (size_t i = 0; i < ks.size(); i++) a.push_back({ks.key[i], (int32_t)i});
        std::sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.first < y.first; });
    }
    inline int32_t find(const char* p, size_t n) const {
        std::string_view q(p, n); size_t lo = 0, hi = a.size();
        while (lo < hi) { size_t m = (lo + hi) >> 1; if (a[m].first < q) lo = m + 1; else hi = m; }
        return (lo < a.size() && a[lo].first == q) ? a[lo].second : -1;
    }
};

// (6b) The same search over an order-preserving 8-byte prefix, so every step
//      is one contiguous load and one integer compare.  If the prefix happens
//      to be injective on the key set -- which build() checks -- the string
//      tiebreak and the final verify disappear entirely.  Same algorithm,
//      different key representation: the gap between this row and the one
//      above is the representation, nothing else.
struct SortedPrefix {
    struct E { uint64_t k; std::string_view sv; int32_t v; };
    std::vector<E> a; bool injective = false;
    void build(const KeySet& ks) {
        for (size_t i = 0; i < ks.size(); i++)
            a.push_back({prefix_key(ks.key[i].data(), ks.key[i].size()), ks.key[i], (int32_t)i});
        std::sort(a.begin(), a.end(), [](const E& x, const E& y) {
            return x.k != y.k ? x.k < y.k : x.sv < y.sv; });
        injective = true;
        for (auto& k : ks.key) if (k.size() > 8) { injective = false; break; }
        for (size_t i = 1; i < a.size() && injective; i++) if (a[i].k == a[i - 1].k) injective = false;
    }
    inline int32_t find(const char* p, size_t n) const {
        uint64_t q = prefix_key(p, n); size_t lo = 0, hi = a.size();
        if (injective) {
            while (lo < hi) { size_t m = (lo + hi) >> 1; if (a[m].k < q) lo = m + 1; else hi = m; }
            return (lo < a.size() && a[lo].k == q && a[lo].sv.size() == n) ? a[lo].v : -1;
        }
        std::string_view s(p, n);
        while (lo < hi) { size_t m = (lo + hi) >> 1;
            if (a[m].k < q) lo = m + 1; else if (a[m].k > q) hi = m;
            else { if (a[m].sv < s) lo = m + 1; else hi = m; } }
        return (lo < a.size() && a[lo].sv == s) ? a[lo].v : -1;
    }
};

} // namespace lookup
