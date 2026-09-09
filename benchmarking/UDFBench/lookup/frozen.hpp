#pragma once
#include "lookup.hpp"
#include <frozen/string.h>
#include <frozen/unordered_map.h>

// frozen (https://github.com/serge-sans-paille/frozen) builds its perfect hash
// AT COMPILE TIME from a constexpr key list -- which is exactly the position a
// UDF pass is in, since `bin/constants.hpp` already carries the literal.  The
// two candidates here wrap a frozen map in the same find() interface as every
// structure in lookup.hpp, so they are timed the same way.
namespace lookup {

// The key index frozen stores is the same index KeySet uses, so values (the
// currency rates) are looked up identically to every other structure.
template <class Map>
struct Frozen {
    const Map* map = nullptr;
    void build(const KeySet&, const Map& m) { map = &m; }
    inline int32_t find(const char* p, size_t n) const {
        auto it = map->find(frozen::string(p, n));
        return it == map->end() ? -1 : it->second;
    }
};

// A bloom prefilter in front of frozen.  Unlike BloomFlat, the filter cannot
// share its hash with the table: frozen insists on its own (elsa), so a probe
// that passes pays for a second, dependent hash.  Whether the rejected misses
// are worth that is the question this row exists to answer.
//
// The filter hashes byte by byte, like everything else here: the probe is the
// UDF's own key buffer, so nothing may read past the length it was given.
template <class Map>
struct BloomFrozen {
    const Map* map = nullptr;
    std::vector<uint64_t> bits;
    size_t nbits = 0;
    void build(const KeySet& ks, const Map& m) {
        map = &m;
        nbits = 1; while (nbits < ks.size() * 16) nbits <<= 1;
        bits.assign(nbits / 64, 0);
        for (auto& k : ks.key) {
            uint64_t h = hash_bytes(k.data(), k.size());
            size_t a = h & (nbits - 1), b = (h >> 32) & (nbits - 1);
            bits[a >> 6] |= 1ull << (a & 63); bits[b >> 6] |= 1ull << (b & 63);
        }
    }
    inline int32_t find(const char* p, size_t n) const {
        uint64_t h = hash_bytes(p, n);
        size_t a = h & (nbits - 1), b = (h >> 32) & (nbits - 1);
        if (!(((bits[a >> 6] >> (a & 63)) & 1) && ((bits[b >> 6] >> (b & 63)) & 1))) return -1;
        auto it = map->find(frozen::string(p, n));
        return it == map->end() ? -1 : it->second;
    }
};

} // namespace lookup
