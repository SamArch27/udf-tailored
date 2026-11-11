#ifndef BUILTIN_COMMONS_H
#define BUILTIN_COMMONS_H
#include <cstdlib>
#include <atomic>
#include <memory>
#include<memory>
#include <new>
#include<vector>
#include <cstdint>
#include <string>
#include <string_view>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <algorithm>
#include <tuple>
#include <utility>
#include <initializer_list>
#include <unordered_set>
#include <cstring>
namespace builtin {
    // ---------------------------------------------------------------------
    // All HiPy-internal failure paths (index errors, parse errors, etc.)
    // signal failure by throwing this directly -- an ordinary C++
    // exception, not a sticky error code. It's caught only where Python
    // source has an explicit try/except (the try_except/try_or_default
    // builtins generate a real try/catch for that); an unrecovered error
    // propagates as a normal uncaught exception all the way out of the
    // generated main(), terminating the process, exactly like an
    // unhandled exception would in plain Python.
    // ---------------------------------------------------------------------
    class HipyError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    // ---------------------------------------------------------------------
    // Thread-local state, read cheaply. The UDFs are a shared library DuckDB dlopen()s, where a
    // thread_local's default access is a call (__tls_get_addr) to find this thread's block. Small
    // trivially-initialized ones are therefore initial-exec -- one fs-relative load -- and a large
    // or constructed one is reached through hipy_tls<T, Tag>(): an initial-exec pointer to it on
    // the heap, set the first time on each thread. Initial-exec places the library's whole TLS
    // block in the static TLS a dlopen'ed library may use (glibc: 512 bytes spare by default),
    // so nothing large may be thread_local itself.
    // ---------------------------------------------------------------------
#define HIPY_TLS_IE __attribute__((tls_model("initial-exec")))
    template <class T, class Tag = T>
    inline T& hipy_tls() {
        HIPY_TLS_IE static thread_local T* p = nullptr;
        if (__builtin_expect(p == nullptr, 0)) {
            // (on the heap, owned by an 8-byte thread_local: initial-exec puts the library's whole
            // TLS block in the static TLS, so the block itself must stay small)
            static thread_local std::unique_ptr<T> owner;
            owner.reset(new T());
            p = owner.get();
        }
        return *p;
    }

    // ---------------------------------------------------------------------
    // Sticky "null" flag: set whenever a value that was conceptually
    // Python's `None` (e.g. a `return None` guard/sentinel branch such as
    // `attempt = helper(...); if attempt: ...`) gets merged with a real,
    // concretely-typed branch. HiPy has no Optional/nullable type, so
    // instead of carrying `None` itself, the compiler substitutes a
    // default-constructed value of whatever type the other branch has
    // (see hipy/value.py's VoidValue.__merge__) and records that the
    // substitution happened here. This is observational only -- nothing
    // currently branches on it automatically -- callers that care can
    // check hipy_is_null()/hipy_take_null() after a call that might have
    // taken this path.
    //
    // thread_local so it is safe if multiple UDF invocations ever run
    // concurrently on different threads.
    // ---------------------------------------------------------------------
    HIPY_TLS_IE inline thread_local bool hipy_null_flag = false;

    inline void hipy_set_null() {
        hipy_null_flag = true;
    }

    inline bool hipy_is_null() {
        return hipy_null_flag;
    }

    inline bool hipy_take_null() {
        bool was_null = hipy_null_flag;
        hipy_null_flag = false;
        return was_null;
    }

    inline void hipy_clear_null() {
        hipy_null_flag = false;
    }

    // ---------------------------------------------------------------------
    // "Fallback requested" flag: set by compiled code that finds it cannot be sure to compute
    // what CPython would -- a typed JSON handle (builtin.h) reading a value that does not have
    // the speculated type, or a string operation whose compiled form is only right for ASCII
    // meeting other text. The operation returns an empty stand-in and the compiled code keeps
    // running, unchecked; whatever it returns (or throws) after that is discarded by the one
    // caller that checks the flag: the DuckDB wrapper (cppbackend/__init__.py's
    // generate_duckdb_wrapper), which then runs the original Python UDF on that row instead.
    // Sticky and thread_local, like the null flag. Code compiled without a Python fallback
    // never reads it.
    // ---------------------------------------------------------------------
    HIPY_TLS_IE inline thread_local bool hipy_fallback_flag = false;
    inline std::atomic<uint64_t> hipy_fallback_count{0};      // rows answered by CPython (statistics)

    inline void hipy_request_fallback() { hipy_fallback_flag = true; }

    // Forced guard misses (the paper's hint-correctness sweep only): built with
    // -DHIPY_FORCEABLE_GUARDS, a fraction HIPY_GUARD_FAIL_RATE (0..1, environment) of the rows
    // fail every type and shape guard as a row that does not match its hint would -- spread
    // evenly, the same rows every run; the DuckDB wrapper decides once per row. Without the macro
    // the check is a constant false and compiles away.
    // The DuckDB wrapper's row number on this thread (0: not in a wrapper's row loop): what lets
    // the calls of one row share a parsed JSON document (builtin.h's JSON row cache).
    HIPY_TLS_IE inline thread_local uint64_t hipy_row_epoch = 0;
#ifdef HIPY_FORCEABLE_GUARDS
    // (initial-exec: every guard reads this, and in a shared library a thread_local's default
    // access is a __tls_get_addr call -- a cost of the test harness, not of a hint; one bool
    // fits in the static TLS a dlopen'ed library may use)
    HIPY_TLS_IE inline thread_local bool hipy_guard_miss = false;
    inline double hipy_guard_fail_rate() {
        static const double rate = [] { const char* v = std::getenv("HIPY_GUARD_FAIL_RATE"); return v ? std::atof(v) : 0.0; }();
        return rate;
    }
    inline void hipy_next_row_guard() {
        ++hipy_row_epoch;
        HIPY_TLS_IE static thread_local double acc = 0.0;
        acc += hipy_guard_fail_rate();
        hipy_guard_miss = acc >= 1.0 - 1e-9;
        if (hipy_guard_miss) acc -= 1.0;
    }
    inline bool hipy_forced_miss() { return hipy_guard_miss; }
    // A row whose guards were drawn already (hipy_next_row_guard, in a shape fast path's first
    // pass over the chunk, see generate_duckdb_wrapper): a new row, with that draw.
    inline void hipy_row_guard_as(bool miss) { ++hipy_row_epoch; hipy_guard_miss = miss; }
#else
    inline void hipy_next_row_guard() { ++hipy_row_epoch; }
    constexpr bool hipy_forced_miss() { return false; }
    inline void hipy_row_guard_as(bool) { ++hipy_row_epoch; }
#endif
    inline bool hipy_fallback_pending() { return hipy_fallback_flag; }
    inline void hipy_clear_fallback() { hipy_fallback_flag = false; }
    inline bool hipy_take_fallback() {
        bool requested = hipy_fallback_flag;
        hipy_fallback_flag = false;
        if (requested) hipy_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return requested;
    }
    // The same, on the flag found once: a thread_local's address is the same for as long as the
    // thread runs, so the DuckDB wrapper (generate_duckdb_wrapper) takes the flags' addresses
    // once per chunk and reads and clears them through those for every row -- in a shared
    // library each direct access costs a TLS lookup (a __tls_get_addr call, or a TLS-descriptor
    // call with -mtls-dialect=gnu2).
    inline bool hipy_take_fallback(bool& flag) {
        bool requested = flag;
        flag = false;
        if (requested) hipy_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return requested;
    }
    inline bool hipy_take(bool& flag) {
        bool was = flag;
        flag = false;
        return was;
    }
    // A typed body's request taken by hipy.speculative.compile_typed_multi's dispatcher, which
    // then tries the next type: not a CPython row (counted apart, as a retry).
    inline std::atomic<uint64_t> hipy_retry_count{0};
    inline bool hipy_take_fallback_retry() {
        bool requested = hipy_fallback_flag;
        hipy_fallback_flag = false;
        if (requested) hipy_retry_count.fetch_add(1, std::memory_order_relaxed);
        return requested;
    }

    // ---------------------------------------------------------------------
    // "Try body failed" flag, the exception-free counterpart of a throw
    // inside a try/except body. A generated try_fnN (and only those -- see
    // CPPBackend._in_try_fn) that hits a failure in a builtin with a
    // non-throwing "try" form (json.loads, int(), ...) calls
    // hipy_fail_try() and returns a default-constructed result instead of
    // throwing; the try_except call site reads it with hipy_take_try_failed()
    // immediately after the call returns and runs the except body if set.
    // Nothing runs between the set and that read (the set sits directly
    // before the `return`), so the flag never outlives one call. Failures
    // that still throw (anything without a "try" form, or inside nested
    // helper functions) keep going through the call site's catch(...).
    // thread_local for the same reason as hipy_null_flag.
    // ---------------------------------------------------------------------
    HIPY_TLS_IE inline thread_local bool hipy_try_failed_flag = false;

    inline void hipy_fail_try() {
        hipy_try_failed_flag = true;
    }

    inline bool hipy_take_try_failed() {
        bool failed = hipy_try_failed_flag;
        hipy_try_failed_flag = false;
        return failed;
    }

    // ---------------------------------------------------------------------
    // Heterogeneous (C++20 "transparent") hash/equality for std::string
    // keys in std::unordered_set<std::string>/std::unordered_map<std::string, V>.
    //
    // Without these, .find()/.count()/.contains() on such a container only
    // has an overload taking `const std::string&` (the container's own
    // key_type), so calling it with a std::string_view -- e.g. a
    // substr_view() result the view_analysis.py pass proved safe to keep
    // as a non-owning view -- can't bind directly: std::string's
    // constructor from std::string_view is deliberately explicit (see
    // builtin.h), so the call site would need `.find(std::string(sv))`,
    // materializing exactly the allocation view_analysis was introduced
    // to eliminate in the first place.
    //
    // C++20 (P0919) lets an unordered container's lookup functions accept
    // any key type K2 != key_type, as long as both Hash and KeyEqual
    // declare `is_transparent` and provide (or inherit, via overloading)
    // an operator() for K2 -- see [unord.req.general]. Defining Hash to
    // hash via std::hash<std::string_view> (identical hash values for a
    // string_view and an equal-content string, since std::hash<std::string>
    // and std::hash<std::string_view> are both required to produce the
    // same hash for equal character sequences) and KeyEqual to compare via
    // std::string_view's own operator== (which already compares
    // string/string_view/const char* interchangeably) is what makes
    // set.contains/dict.contains/dict.get's codegen (see
    // hipy/cppbackend/__init__.py) able to pass a std::string_view key
    // straight through to .find()/.count()/.contains() with zero
    // allocation, for both a plain owned string and a view alike.
    //
    // Every std::unordered_set<std::string>/std::unordered_map<std::string, V>
    // the code generator emits uses these instead of the container's
    // default (non-transparent) std::hash<std::string>/std::equal_to<std::string>
    // -- see generate_set_cpp_type/generate_dict_cpp_type in
    // hipy/cppbackend/__init__.py. Containers keyed by anything other than
    // a plain string (int, tuple, ...) are untouched; there's no
    // view-vs-owned distinction to bridge for those.
    // ---------------------------------------------------------------------
    // The hash itself: wyhash-style (a 64x64->128 multiply folded), much cheaper than
    // std::hash's MurmurHash for the short words, names and tokens UDFs key their sets and
    // dicts by -- up to 16 bytes are two overlapping loads and one multiply. Only ever used
    // inside one process (no hash value is stored or compared across builds).
    inline uint64_t hash_mix(uint64_t a, uint64_t b) {
        const __uint128_t r = static_cast<__uint128_t>(a ^ 0xa0761d6478bd642full) * (b ^ 0xe7037ed1a0b428dbull);
        return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
    }
    inline uint64_t hash_bytes(const char* p, size_t n) {
        uint64_t a, b, seed = 0x8ebc6af09c88c6e3ull ^ n;
        if (n <= 16) {
            if (n >= 8) {
                std::memcpy(&a, p, 8); std::memcpy(&b, p + n - 8, 8);
            } else if (n >= 4) {
                uint32_t x, y; std::memcpy(&x, p, 4); std::memcpy(&y, p + n - 4, 4);
                a = x; b = y;
            } else if (n > 0) {
                a = (static_cast<uint64_t>(static_cast<unsigned char>(p[0])) << 16) |
                    (static_cast<uint64_t>(static_cast<unsigned char>(p[n >> 1])) << 8) |
                    static_cast<unsigned char>(p[n - 1]);
                b = 0;
            } else {
                a = b = 0;
            }
        } else {
            size_t i = 0;
            for (; i + 16 < n; i += 16) {
                std::memcpy(&a, p + i, 8); std::memcpy(&b, p + i + 8, 8);
                seed = hash_mix(a ^ 0x589965cc75374cc3ull, b ^ seed);
            }
            std::memcpy(&a, p + n - 16, 8); std::memcpy(&b, p + n - 8, 8);
        }
        return hash_mix(0x1d8e4e27c47d124full ^ n, hash_mix(a ^ 0xa0761d6478bd642full, b ^ seed));
    }

    struct transparent_string_hash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const { return hash_bytes(sv.data(), sv.size()); }
        size_t operator()(const std::string& s) const { return hash_bytes(s.data(), s.size()); }
        size_t operator()(const char* s) const { return (*this)(std::string_view(s)); }
    };

    struct transparent_string_equal {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const { return a == b; }
    };

    // ---------------------------------------------------------------------
    // ordered_map: the C++ representation of a Python dict. Iterates in insertion order, as a
    // Python dict does (a std::unordered_map iterates in hash order, so `for k in d`,
    // heapq.nlargest over a Counter's ties, ... came out in a different order than CPython's).
    //
    // Entries live in one vector, in insertion order; an open-addressing table of entry
    // positions (linear probing, at most half full) finds them by key. A key's position is
    // fixed once inserted (Python's rule too: re-assigning d[k] keeps k where it was). Python
    // dicts here never lose an entry (no del/pop in the compiled subset), so no erase.
    //
    // Lookups (find/contains/count) are heterogeneous whenever Hash/Eq are transparent: a
    // std::string_view key looks up a string-keyed map without building a std::string.
    // ---------------------------------------------------------------------
    template<class K, class V, class Hash = std::hash<K>, class Eq = std::equal_to<K>>
    class ordered_map {
    public:
        using key_type = K;
        using mapped_type = V;
        using value_type = std::pair<K, V>;
        using iterator = typename std::vector<value_type>::iterator;
        using const_iterator = typename std::vector<value_type>::const_iterator;

        ordered_map() = default;
        ordered_map(std::initializer_list<std::pair<const K, V>> init) {
            reserve(init.size());
            for (auto& kv : init) try_emplace(kv.first, kv.second);
        }

        size_t size() const { return entries_.size(); }
        bool empty() const { return entries_.empty(); }
        iterator begin() { return entries_.begin(); }
        iterator end() { return entries_.end(); }
        const_iterator begin() const { return entries_.begin(); }
        const_iterator end() const { return entries_.end(); }

        void reserve(size_t n) {
            entries_.reserve(n);
            hashes_.reserve(n);
            if (n * 2 > slots_.size()) rehash(n * 2);
        }

        template<class Q>
        iterator find(const Q& key) {
            size_t i = lookup(key, Hash{}(key));
            return i == npos ? entries_.end() : entries_.begin() + i;
        }
        template<class Q>
        const_iterator find(const Q& key) const {
            size_t i = lookup(key, Hash{}(key));
            return i == npos ? entries_.end() : entries_.begin() + i;
        }
        template<class Q>
        bool contains(const Q& key) const { return lookup(key, Hash{}(key)) != npos; }
        template<class Q>
        size_t count(const Q& key) const { return contains(key) ? 1 : 0; }

        // inserts (k, V(args...)) unless k is already there; never overwrites
        template<class KK, class... Args>
        std::pair<iterator, bool> try_emplace(KK&& key, Args&&... args) {
            size_t h = Hash{}(key);
            size_t i = lookup(key, h);
            if (i != npos) return {entries_.begin() + i, false};
            if ((entries_.size() + 1) * 2 > slots_.size()) rehash(std::max<size_t>(16, slots_.size() * 2));
            entries_.emplace_back(std::piecewise_construct, std::forward_as_tuple(std::forward<KK>(key)),
                                  std::forward_as_tuple(std::forward<Args>(args)...));
            hashes_.push_back(h);
            place(entries_.size() - 1, h);
            return {entries_.end() - 1, true};
        }
        template<class KK, class VV>
        std::pair<iterator, bool> emplace(KK&& key, VV&& value) {
            return try_emplace(std::forward<KK>(key), std::forward<VV>(value));
        }
        std::pair<iterator, bool> insert(value_type kv) {
            return try_emplace(std::move(kv.first), std::move(kv.second));
        }
        V& operator[](const K& key) { return try_emplace(key).first->second; }
        V& operator[](K&& key) { return try_emplace(std::move(key)).first->second; }

        bool operator==(const ordered_map& other) const {     // Python: same items, any order
            if (size() != other.size()) return false;
            for (auto& kv : entries_) {
                auto it = other.find(kv.first);
                if (it == other.end() || !(it->second == kv.second)) return false;
            }
            return true;
        }

    private:
        static constexpr size_t npos = static_cast<size_t>(-1);
        std::vector<value_type> entries_;
        std::vector<size_t> hashes_;
        std::vector<uint32_t> slots_;     // 0 = empty, else entry position + 1; size a power of two

        template<class Q>
        size_t lookup(const Q& key, size_t h) const {
            if (slots_.empty()) return npos;
            size_t mask = slots_.size() - 1;
            for (size_t j = h & mask;; j = (j + 1) & mask) {
                uint32_t s = slots_[j];
                if (s == 0) return npos;
                if (hashes_[s - 1] == h && Eq{}(entries_[s - 1].first, key)) return s - 1;
            }
        }
        void place(size_t i, size_t h) {
            size_t mask = slots_.size() - 1;
            size_t j = h & mask;
            while (slots_[j] != 0) j = (j + 1) & mask;
            slots_[j] = static_cast<uint32_t>(i + 1);
        }
        void rehash(size_t n) {
            size_t cap = 16;
            while (cap < n) cap *= 2;
            slots_.assign(cap, 0);
            for (size_t i = 0; i < entries_.size(); i++) place(i, hashes_[i]);
        }
    };

    // ---------------------------------------------------------------------
    // Recycled string buffers. A UDF returning a list of strings (combinations: one JSON string
    // per pair) allocates every string, and the DuckDB wrapper frees them all right after copying
    // them into the result vector. The wrapper hands their buffers back here instead
    // (hipy_duck::recycle), and the builtins that build a new string of known size (join_list,
    // json_join_list, concat_n) take one from here: no malloc/free per string once warm. Per
    // thread, bounded.
    // ---------------------------------------------------------------------
    struct StringPoolTag {};
    inline std::vector<std::string>& hipy_string_pool() { return hipy_tls<std::vector<std::string>, StringPoolTag>(); }
    // s = [data, data + n), with at least 64 bytes of capacity past the end (simdjson's
    // SIMDJSON_PADDING): simdjson's parse(const std::string&) reads the string where it is only
    // when it has that much room after it, and otherwise copies it into a padded buffer first.
    inline void assign_padded(std::string& s, const char* data, size_t n) {
        if (s.capacity() < n + 64) s.reserve(std::max(n + 64, 2 * s.capacity()));   // (geometric: rows that keep getting longer reallocate rarely)
        s.assign(data, n);
    }

    inline std::string pooled_string(size_t reserve) {
        auto& pool = hipy_string_pool();
        if (!pool.empty()) {
            std::string s = std::move(pool.back());
            pool.pop_back();
            s.clear();
            if (s.capacity() < reserve) s.reserve(reserve);
            return s;
        }
        std::string s;
        s.reserve(reserve);
        return s;
    }
    inline void recycle_string(std::string&& s) {
        auto& pool = hipy_string_pool();
        if (s.capacity() > 15 && pool.size() < 1024) pool.push_back(std::move(s));
    }

    template<typename V>
    using string_keyed_map = ordered_map<std::string, V, transparent_string_hash, transparent_string_equal>;

    // ---------------------------------------------------------------------
    // string_set: the C++ representation of a Python set of str -- ordered_map's layout without
    // values: the strings in one vector (iterated in insertion order), an open-addressing table
    // of their positions (linear probing, at most half full) with each one's hash kept beside
    // it. Against std::unordered_set: no allocation per element, no pointer chasing, a probe
    // compares a hash before a string. Heterogeneous: a std::string_view is looked up, and
    // inserted only when absent, without building a std::string first. No erase (the compiled
    // subset has no set.remove/discard).
    // ---------------------------------------------------------------------
    class string_set_impl {
    public:
        using value_type = std::string;
        using key_type = std::string;
        using const_iterator = std::vector<std::string>::const_iterator;
        using iterator = const_iterator;

        string_set_impl() = default;
        template<class It>
        string_set_impl(It first, It last) { insert(first, last); }
        string_set_impl(std::initializer_list<std::string> init) { insert(init.begin(), init.end()); }

        size_t size() const { return keys_.size(); }
        bool empty() const { return keys_.empty(); }
        const_iterator begin() const { return keys_.begin(); }
        const_iterator end() const { return keys_.end(); }
        void reserve(size_t n) {
            keys_.reserve(n);
            hashes_.reserve(n);
            if (n * 2 > slots_.size()) rehash(n * 2);
        }

        bool contains(std::string_view k) const { return lookup(k, transparent_string_hash{}(k)) != npos; }
        size_t count(std::string_view k) const { return contains(k) ? 1 : 0; }
        const_iterator find(std::string_view k) const {
            size_t i = lookup(k, transparent_string_hash{}(k));
            return i == npos ? keys_.end() : keys_.begin() + i;
        }

        std::pair<const_iterator, bool> insert(std::string&& k) { return add(std::string_view(k), &k); }
        std::pair<const_iterator, bool> insert(const std::string& k) { return add(std::string_view(k), nullptr); }
        std::pair<const_iterator, bool> insert(std::string_view k) { return add(k, nullptr); }
        std::pair<const_iterator, bool> insert(const char* k) { return add(std::string_view(k), nullptr); }
        template<class It>
        void insert(It first, It last) { for (; first != last; ++first) insert(*first); }
        template<class T>
        std::pair<const_iterator, bool> emplace(T&& k) { return insert(std::forward<T>(k)); }

        bool operator==(const string_set_impl& other) const {     // Python: same elements, any order
            if (size() != other.size()) return false;
            for (auto& k : keys_) if (!other.contains(k)) return false;
            return true;
        }

    private:
        static constexpr size_t npos = static_cast<size_t>(-1);
        std::vector<std::string> keys_;
        std::vector<size_t> hashes_;
        std::vector<uint32_t> slots_;     // 0 = empty, else position + 1; size a power of two

        std::pair<const_iterator, bool> add(std::string_view k, std::string* owned) {
            const size_t h = transparent_string_hash{}(k);
            size_t i = lookup(k, h);
            if (i != npos) return {keys_.begin() + i, false};
            if ((keys_.size() + 1) * 2 > slots_.size()) rehash(std::max<size_t>(16, slots_.size() * 2));
            if (owned) keys_.push_back(std::move(*owned)); else keys_.emplace_back(k);
            hashes_.push_back(h);
            place(keys_.size() - 1, h);
            return {keys_.end() - 1, true};
        }
        size_t lookup(std::string_view k, size_t h) const {
            if (slots_.empty()) return npos;
            const size_t mask = slots_.size() - 1;
            for (size_t j = h & mask;; j = (j + 1) & mask) {
                const uint32_t s = slots_[j];
                if (s == 0) return npos;
                if (hashes_[s - 1] == h && std::string_view(keys_[s - 1]) == k) return s - 1;
            }
        }
        void place(size_t i, size_t h) {
            const size_t mask = slots_.size() - 1;
            size_t j = h & mask;
            while (slots_[j] != 0) j = (j + 1) & mask;
            slots_[j] = static_cast<uint32_t>(i + 1);
        }
        void rehash(size_t n) {
            size_t cap = 16;
            while (cap < n) cap *= 2;
            slots_.assign(cap, 0);
            for (size_t i = 0; i < keys_.size(); i++) place(i, hashes_[i]);
        }
    };
    using string_set = string_set_impl;

}
namespace builtin {
    // ---------------------------------------------------------------------
    // A std::shared_ptr-API-compatible smart pointer with a *non-atomic*
    // refcount, used for every list/dict/set/array/column/table value
    // HiPy generates.
    //
    // Why this is safe: each UDF invocation runs start-to-finish on a
    // single thread (the generated main()'s row loop -- see
    // udf_eval.cpp/standalone.cpp -- is a plain sequential for-loop; there
    // is no std::thread/thread pool/async anywhere in the generated code
    // or its runtime harness), and no list/dict/set/array/column/table
    // value is ever cached or shared *across* calls -- every such object
    // is created, copied and destroyed exclusively by the single thread
    // executing the call that produced it. (DuckDB does run calls on
    // several threads at once: the one ref_ptr shared across calls, a
    // constant set or dict literal hoisted to a global by cppbackend, is
    // therefore immortal -- see make_immortal_ref.) That makes std::shared_ptr's
    // atomic refcount pure overhead for these types: ref_ptr gives the
    // same ownership/copy semantics without it. (This does not apply to
    // Apache Arrow's own shared_ptr<arrow::...> handles, which Arrow's
    // compute kernels may share across its own internal thread pool --
    // those are left as plain std::shared_ptr and are never wrapped here.)
    // ---------------------------------------------------------------------
    template<class T>
    class ref_ptr {
        // Refcount and object live in ONE heap allocation (like
        // std::make_shared), and the handle is ONE pointer to that block.
        // (std::shared_ptr needs a second pointer only to support aliasing
        // and conversion to base classes, neither of which ref_ptr offers.)
        // `storage` is raw, suitably aligned bytes: the T is
        // placement-constructed by make_ref and destroyed explicitly in
        // release(), so Block has a trivial destructor and `delete block_`
        // only frees memory.
        struct Block {
            long count;
            alignas(T) unsigned char storage[sizeof(T)];
        };

    public:
        ref_ptr() noexcept : block_(nullptr) {}
        ref_ptr(std::nullptr_t) noexcept : block_(nullptr) {}

        ref_ptr(const ref_ptr& other) noexcept : block_(other.block_) {
            retain();
        }
        ref_ptr(ref_ptr&& other) noexcept : block_(other.block_) {
            other.block_ = nullptr;
        }
        ref_ptr& operator=(const ref_ptr& other) noexcept {
            if (this != &other) {
                release();
                block_ = other.block_;
                retain();
            }
            return *this;
        }
        ref_ptr& operator=(ref_ptr&& other) noexcept {
            if (this != &other) {
                release();
                block_ = other.block_;
                other.block_ = nullptr;
            }
            return *this;
        }
        ref_ptr& operator=(std::nullptr_t) noexcept {
            release();
            return *this;
        }
        ~ref_ptr() { release(); }

        // Matches std::shared_ptr::reset(): drops this ref_ptr's own
        // reference (decrementing/freeing as release() always does) and
        // leaves it null, without affecting any other ref_ptr that
        // still shares the same object.
        void reset() noexcept { release(); }

        // operator*/-> are a constant offset from block_ (no null check;
        // dereferencing a null ref_ptr is UB exactly as for a raw pointer).
        T& operator*() const noexcept { return *obj(); }
        T* operator->() const noexcept { return obj(); }
        T* get() const noexcept { return block_ ? obj() : nullptr; }
        explicit operator bool() const noexcept { return block_ != nullptr; }
        long use_count() const noexcept { return block_ ? block_->count : 0; }  // (kImmortal: -1)

        friend bool operator==(const ref_ptr& a, const ref_ptr& b) noexcept { return a.block_ == b.block_; }
        friend bool operator!=(const ref_ptr& a, const ref_ptr& b) noexcept { return a.block_ != b.block_; }
        friend bool operator==(const ref_ptr& a, std::nullptr_t) noexcept { return a.block_ == nullptr; }
        friend bool operator!=(const ref_ptr& a, std::nullptr_t) noexcept { return a.block_ != nullptr; }

        template<class U, class... Args>
        friend ref_ptr<U> make_ref(Args&&... args);
        template<class U, class... Args>
        friend ref_ptr<U> make_immortal_ref(Args&&... args);

    private:
        explicit ref_ptr(Block* block) noexcept : block_(block) {}

        T* obj() const noexcept {
            return std::launder(reinterpret_cast<T*>(block_->storage));
        }

        // An immortal block (make_immortal_ref) has count kImmortal, which copies and
        // destructors only read: it is never written after construction, so any number of
        // threads may copy and drop handles to it at once.
        static constexpr long kImmortal = -1;

        void retain() noexcept {
            if (block_ && block_->count != kImmortal) ++block_->count;
        }

        void release() noexcept {
            if (block_) {
                if (block_->count != kImmortal && --block_->count == 0) {
                    obj()->~T();
                    delete block_;
                }
                block_ = nullptr;
            }
        }

        Block* block_;
    };

    template<class T, class... Args>
    ref_ptr<T> make_ref(Args&&... args) {
        using Block = typename ref_ptr<T>::Block;
        Block* block = new Block;
        try {
            ::new (static_cast<void*>(block->storage)) T(std::forward<Args>(args)...);
        } catch (...) {
            delete block;
            throw;
        }
        block->count = 1;
        return ref_ptr<T>(block);
    }

    // A ref_ptr to an object that lives for the rest of the process and is never
    // refcounted: for the constant set and dict literals cppbackend hoists to globals.
    // They are read-only, and a copy of a handle to one (HiPy's code does copy them, e.g.
    // into a tuple) neither writes the count nor ever frees the object, so one global is
    // safe under DuckDB's worker threads without a per-thread copy.
    template<class T, class... Args>
    ref_ptr<T> make_immortal_ref(Args&&... args) {
        using Block = typename ref_ptr<T>::Block;
        Block* block = new Block;  // (never freed: process lifetime, like any global)
        ::new (static_cast<void*>(block->storage)) T(std::forward<Args>(args)...);
        block->count = ref_ptr<T>::kImmortal;
        return ref_ptr<T>(block);
    }

    // ---------------------------------------------------------------------
    // A non-owning, non-refcounted stand-in for ref_ptr<T> with the same
    // API surface (operator*, operator->, get(), explicit operator bool(),
    // equality) -- used only for values hipy/opt/escape_analysis.py has
    // proven never escape the function that creates them (never returned,
    // never handed to another compiled function, never stored as an
    // element of another container -- see that module for the exact
    // soundness condition). Because generated code only ever touches such
    // a value through this same -> / * interface, wherever hipy/cppbackend
    // emits stack_ptr<T> in place of ref_ptr<T> for a proven-safe
    // value's type, every other already-generated call site (append,
    // sort, packing into a read-only-input tuple and passing that by
    // value into a loop function once per element, ...) keeps compiling
    // and behaving identically -- copying a stack_ptr copies a raw
    // pointer, exactly as copying a ref_ptr copies a pointer plus bumping
    // a refcount, just without the refcount or the heap allocation behind
    // it. The pointee itself is a plain local T the codegen declares on
    // the stack once, at the point the value is "created"; this class
    // only ever holds a *view* into that object, and relies on the
    // enclosing function's own stack frame to manage the pointee's
    // lifetime via ordinary RAII, exactly as it would for any other local
    // variable never escaping its own scope. This is safe *because*
    // escape_analysis.py already proved no stack_ptr copy can ever
    // be read through after the pointee's stack frame has unwound -- this
    // class enforces nothing on its own and must never be handed a
    // pointee whose lifetime hasn't been proven this way.
    // ---------------------------------------------------------------------
    template<class T>
    class stack_ptr {
    public:
        stack_ptr() noexcept : ptr_(nullptr) {}
        stack_ptr(std::nullptr_t) noexcept : ptr_(nullptr) {}
        explicit stack_ptr(T* p) noexcept : ptr_(p) {}

        stack_ptr(const stack_ptr&) noexcept = default;
        stack_ptr(stack_ptr&&) noexcept = default;
        stack_ptr& operator=(const stack_ptr&) noexcept = default;
        stack_ptr& operator=(stack_ptr&&) noexcept = default;
        stack_ptr& operator=(std::nullptr_t) noexcept { ptr_ = nullptr; return *this; }
        ~stack_ptr() = default;

        void reset() noexcept { ptr_ = nullptr; }

        T& operator*() const noexcept { return *ptr_; }
        T* operator->() const noexcept { return ptr_; }
        T* get() const noexcept { return ptr_; }
        explicit operator bool() const noexcept { return ptr_ != nullptr; }

        friend bool operator==(const stack_ptr& a, const stack_ptr& b) noexcept { return a.ptr_ == b.ptr_; }
        friend bool operator!=(const stack_ptr& a, const stack_ptr& b) noexcept { return a.ptr_ != b.ptr_; }
        friend bool operator==(const stack_ptr& a, std::nullptr_t) noexcept { return a.ptr_ == nullptr; }
        friend bool operator!=(const stack_ptr& a, std::nullptr_t) noexcept { return a.ptr_ != nullptr; }

    private:
        T* ptr_;
    };

    template<class ElT>
    using List=ref_ptr<std::vector<ElT>>;
    template<typename FuncT, typename ClosureT>
    class bound_fn {
    public:
        bound_fn(FuncT func, ClosureT closure) : func_(func), closure_(closure) {
        }

        template<typename... Args>
        auto operator()(Args&&... args) const {
            return call(std::index_sequence_for<Args...>(), std::forward<Args>(args)...);
        }

    private:
        template<std::size_t... Is, typename... Args>
        auto call(std::index_sequence<Is...>, Args&&... args) const {
            return func_(std::forward<Args>(args)..., closure_);
        }

        FuncT func_;
        ClosureT closure_;
    };
}
#endif //BUILTIN_COMMONS_H