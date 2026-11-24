# ---------------------------------------------------------------------
# Structure specialization: a read-only constant dict or set with string keys becomes a perfect
# hash table, built at compile time.
#
# A UDF often looks strings up in a literal it never changes -- converttoeuro's
# `euro_equals = {'EUR': 1.00, 'NOK': 11.59, ...}`, filterstopwords' `_stopwords = set([...])`.
# HiPy already hoists such a literal to a process-lifetime global (cppbackend's ir.Constant case);
# a general hash table is still the wrong structure for it: the keys are known now, so a table
# with no collisions -- one probe and one compare per lookup, no chains, no tombstones -- can be
# constructed here, at compile time, and emitted as constant arrays.
#
# Data structure analysis (the soundness condition). The table is only right if the literal is
# read-only: every use of the constant, anywhere in the module, must be the container argument
# of a lookup -- dict.get (d[k], which raises KeyError on a miss exactly as before), dict.contains
# or set.contains -- or a hand-over into a loop body through its read-only-input record, where
# the value read back out is held to the same condition (the record walk is
# escape_analysis.py's: _ascend_record_chain / _record_get_field). Any other use (iteration,
# len(), mutation, returning it, passing it to a function) keeps the ordinary hash table.
#
# The facts recorded for each literal: number of keys, maximum key length in UTF-8 bytes, the
# value type. They pick the table:
#
#   * perfect (at most MAX_PERFECT keys): each key becomes one 64-bit word, and a single odd
#     multiplier M is searched for such that (word * M) >> (64 - b) is collision-free over the
#     keys, with 2^b slots, 2^b = 1, 2, 4 or 8 times |keys| rounded up to a power of two
#     (PERFECT_TRIES multipliers per size). The word is
#       - packed, if every key is at most 7 bytes: the key itself (its bytes, little-endian, and
#         its length in the top byte). A lookup is a length check, one load of the probe's own
#         bytes, one multiply, one compare -- and 8 of them fit one AVX-512 register, which the
#         batched lookups use. converttoeuro's 12 currency codes take this form (16 slots).
#       - hashed, otherwise: a 64-bit hash of the key (builtin::phf::hash_bytes). A lookup hashes
#         the probe, multiplies, and compares the stored hash, then the stored key. Packing is
#         only the faster case of the same table.
#   * hashset: any other key set -- more keys than MAX_PERFECT (filterstopwords' 3,881 words), or
#     no collision-free multiplier found -- is an ordinary hash set
#     (builtin::string_set: open addressing, each key's hash beside it), filled once, when the
#     compiled UDF is loaded. (A two-level perfect hash table, PTHash-style, was no faster than
#     this on filterstopwords' lookups, and slower behind a hot tier: its misses -- most lookups
#     there -- always compared the stored key, where the hash set's stored hashes reject them.)
#
# Runs last in the pipeline (after escape analysis, view analysis and record_by_ref): it changes
# the C++ type of the constant and of every record field that carries it (DictType/SetType
# .phf), which other passes' structural type checks are not prepared for.
# ---------------------------------------------------------------------
import random
from typing import Set

import hipy.ir as ir
from hipy.opt.escape_analysis import (_ModuleIndex, _all_ops, _ascend_record_chain, _record_get_field,
                                      _ITER_FAMILY)

_LOOKUP_ARG = {"dict.get": 0, "dict.contains": 0, "set.contains": 0,
               # (stream_producers.batch_filter_joins: the set the batched lookups probe)
               "scalar.string.split.filter_join_lookup": 5,
               "scalar.string.split_whitespace.filter_join_lookup": 5}
# lookups made by builtin::string::filter_join_lookup (batched, SIMD): a table they probe gets a
# Bloom filter (when large enough) and its hot tier must be a PackedTable
_BATCHED = {"scalar.string.split.filter_join_lookup", "scalar.string.split_whitespace.filter_join_lookup"}
MIN_BLOOM = 256
_MASK = (1 << 64) - 1


# A perfect hash table holds at most MAX_PERFECT keys: past that the multiplier search rarely
# succeeds (a random multiplier is collision-free over 128 keys in 1,024 slots with probability
# ~2.5e-4, so PERFECT_TRIES of them all fail with probability ~3.5e-6), and its largest table,
# 1,024 slots of 8 bytes, still fits in L1.
MAX_PERFECT = 128
PERFECT_TRIES = 50_000


def pack7(b: bytes) -> int:
    """builtin::phf::pack7: up to 7 bytes, little-endian, the length in the top byte."""
    return int.from_bytes(b, "little") | (len(b) << 56)


def _mix(x: int) -> int:
    x ^= x >> 30; x = (x * 0xBF58476D1CE4E5B9) & _MASK
    x ^= x >> 27; x = (x * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def hash_bytes(b: bytes) -> int:
    """builtin::phf::hash_bytes: 8 bytes at a time, little-endian, the tail zero-padded."""
    n = len(b)
    h = 0x9E3779B97F4A7C15 ^ ((n * 0xC2B2AE3D27D4EB4F) & _MASK)
    for i in range(0, n, 8):
        h = ((h ^ int.from_bytes(b[i:i + 8], "little")) * 0xBF58476D1CE4E5B9) & _MASK
        h ^= h >> 29
    return _mix(h)


def is_packable(keys) -> bool:
    return all(len(k) <= 7 for k in keys)


def perfect_word(k: bytes, packed: bool) -> int:
    """The 64-bit word a perfect hash table multiplies: the packed key, or its hash."""
    return pack7(k) if packed else hash_bytes(k)


def build_perfect(keys):
    """(multiplier, bits, packed) with (perfect_word(k) * M) >> (64 - bits) collision-free over
    `keys`, or None."""
    packed = is_packable(keys)
    words = [perfect_word(k, packed) for k in keys]
    n = len(words)
    if n > MAX_PERFECT or len(set(words)) < n:      # (two keys with one 64-bit hash: no multiplier separates them)
        return None
    lo = max(1, (n - 1).bit_length())
    rng = random.Random(0x5EED)
    for bits in range(lo, lo + 4):                  # (1, 2, 4, 8 times the keys, rounded up to a power of two)
        shift = 64 - bits
        for _ in range(PERFECT_TRIES):
            m = rng.getrandbits(64) | 1
            if len({((w * m) & _MASK) >> shift for w in words}) == n:
                return m, bits, packed
    return None



# ---------------------------------------------------------------- analysis ---
_DIRECT_CALLERS = {"try_except", "try_or_default"}     # call a try/except body's closure once


def _receiver(final_record, consumer, idx):
    """Where a record carrying the constant is read back: (function, its parameter that receives
    the record), or None if the record goes anywhere else. Two shapes hand a value in without
    keeping it (escape_analysis.py and record_by_ref.py rely on the same two): a loop builtin's
    read-only-input record, received as the loop function's args[0]; and the closure of a
    try/except body that only try_except / try_or_default calls, received as its last argument."""
    match consumer:
        case ir.CallBuiltin(name=p_name, args=[func_ref, ro, *_rest]) if p_name in _ITER_FAMILY and ro == final_record:
            match func_ref.producer:
                case ir.FunctionRef(func=loop_func, closure=None) if loop_func.args:
                    return loop_func, loop_func.args[0]
            return None
        case ir.FunctionRef(func=fn, closure=c) if c == final_record and fn.args:
            ref_uses = [u for u in idx.uses_by_value.get(consumer.result, []) if not isinstance(u, ir.IfElse)]
            if ref_uses and all(isinstance(u, ir.CallBuiltin) and u.name in _DIRECT_CALLERS for u in ref_uses):
                return fn, fn.args[-1]
    return None


def _is_read_only(value: ir.SSAValue, idx: _ModuleIndex, seen: Set[ir.SSAValue]) -> bool:
    """Every use of `value` is a lookup, or a hand-over into a loop whose read-back value is
    itself read-only (escape_analysis._is_safe's record walk, with only lookups allowed)."""
    if value in seen:
        return False
    seen = seen | {value}
    for op in idx.uses_by_value.get(value, []):
        if isinstance(op, ir.IfElse):
            continue        # the flattening artifact escape_analysis._is_safe explains
        if isinstance(op, ir.CallBuiltin):
            pos = _LOOKUP_ARG.get(op.name)
            if pos is not None and [i for i, a in enumerate(op.args) if a == value] == [pos]:
                continue
            return False
        if isinstance(op, ir.MakeRecord):
            ascended = _ascend_record_chain(value, op, idx)
            if ascended is None:
                return False
            levels, chain, final_record, consumer = ascended
            received = _receiver(final_record, consumer, idx)
            if received is None:
                return False
            loop_func, param = received
            field_get = None
            for key in chain:
                field_get = _record_get_field(loop_func, param, key)
                if field_get is None:
                    break
                param = field_get.result
            if field_get is None:
                continue
            if not _is_read_only(param, idx, seen):
                return False
            continue
        return False
    return True


def _set_phf_along(record_type, path, info):
    t = record_type
    for i, key in enumerate(path):
        member_type = next((mt for m, mt in t.members if m == key), None)
        if member_type is None:
            return
        if i == len(path) - 1:
            member_type.phf = info
        else:
            t = member_type


def _apply(value: ir.SSAValue, idx: _ModuleIndex, info, seen: Set[ir.SSAValue]):
    """Mirrors _is_read_only's walk, setting .phf on every type occurrence along it (as
    escape_analysis._apply_unboxing does for .boxed)."""
    seen = seen | {value}
    value.type.phf = info
    for op in idx.uses_by_value.get(value, []):
        if isinstance(op, ir.MakeRecord):
            levels, chain, final_record, consumer = _ascend_record_chain(value, op, idx)
            for i, (make_record_op, _) in enumerate(levels):
                _set_phf_along(make_record_op.res_type, [levels[j][1] for j in range(i, -1, -1)], info)
            loop_func, param = _receiver(final_record, consumer, idx)
            _set_phf_along(param.type, chain, info)
            field_get = None
            for key in chain:
                field_get = _record_get_field(loop_func, param, key)
                if field_get is None:
                    break
                param = field_get.result
            if field_get is not None and param not in seen:
                _apply(param, idx, info, seen)


_VALUE_TYPES = (ir.IntType, ir.FloatType, ir.BoolType, ir.StringType)


def _candidate(op):
    """(keys as UTF-8 bytes, values or None for a set) if `op` is a constant this pass can
    turn into a table, else None."""
    if not isinstance(op, ir.Constant):
        return None
    v, t = op.v, op.result.type
    if isinstance(v, dict) and isinstance(t, ir.DictType) and isinstance(t.key_type, ir.StringType):
        if not v or not all(isinstance(k, str) for k in v):
            return None
        if not isinstance(t.val_type, _VALUE_TYPES) or getattr(t.val_type, "view", False):
            return None
        if isinstance(t.val_type, ir.IntType) and not all(isinstance(x, int) and not isinstance(x, bool) for x in v.values()):
            return None
        return [k.encode("utf-8", "surrogatepass") for k in v], list(v.values())
    if isinstance(v, (set, frozenset)) and isinstance(t, ir.SetType) and isinstance(t.element_type, ir.StringType):
        if not v or not all(isinstance(k, str) for k in v):
            return None
        return [k.encode("utf-8", "surrogatepass") for k in sorted(v)], None
    return None


# Predicted hot keys (an LLM's hint, benchmarking/UDFBench/extension/predictions.json's
# "hot_keys"): the keys a table's lookups will mostly ask for, each with its predicted share of all
# lookups (a dict key -> share). Set by the caller for one compilation. choose_hot decides from
# the shares which of them -- if any -- go in a small table probed first (builtin::phf::Tiered),
# the rest behind it. Only the speed of a lookup depends on the hint being right: every key is in
# exactly one tier. (A set instead of a dict: no shares, every hinted key that fits goes in the hot
# tier if at least MIN_HOT do -- for tests that need a tier whatever the costs.)
HOT_KEYS = frozenset()
MIN_HOT = 4
MAX_HOT = MAX_PERFECT   # (the hot tier is a perfect hash table)
# What choose_hot decided, per table it was asked about (for tests and the extension's manifest)
DECISIONS = []


def _packed_bits(n):
    """The slot bits build_perfect typically ends up with for n keys (its first tries, lo..lo+3, are
    collision-free only with room to spare): for the cost estimate only."""
    return max(1, (n - 1).bit_length()) + 2


def choose_hot(keys, batched):
    """The indices of `keys` (a table's keys) to put in its hot tier: [] for one table.

    The cost model, per lookup. Every lookup pays the hot tier's probe h; a lookup the hot tier
    answers no longer pays the main table's probe m. (A miss pays the Bloom filter, if any, either
    way -- the batched lookups test it for all 8 keys at once -- so it cancels out.) With the hot
    keys' predicted shares p sorted largest first, a hot tier of the top k saves

        gain(k) = (p_1 + ... + p_k) * m  -  h(slots(k))

    per lookup. h and m are measured once per machine (lookup_costs.py): h is the hot tier's
    probe -- 8 keys at a time by SIMD for batched lookups, one PackedTable::index otherwise (or
    HashedTable::index, once a hot key is longer than 7 bytes) -- at the size the top k need; m is
    the probe of the table behind it (a perfect hash table of the remaining keys if there are at
    most MAX_PERFECT of them, packed or hashed, else a hash set). The k with the largest gain wins,
    if its gain is positive. h grows only in steps (when the hot table outgrows a cache level, or
    its keys stop fitting 7 bytes), so k stops where the next keys' shares no longer pay for the
    next step, or at MAX_HOT. Batched lookups probe the hot tier by SIMD only if it is packed, so
    for them a hot key must be at most 7 bytes."""
    if not HOT_KEYS:
        return []
    fits = [i for i, k in enumerate(keys) if k in HOT_KEYS and (len(k) <= 7 or not batched)]
    if not isinstance(HOT_KEYS, dict):
        return fits if MIN_HOT <= len(fits) < len(keys) else []
    from hipy.opt import lookup_costs
    costs = lookup_costs.get()
    simd = batched and costs["hot_simd"] and min(costs["hot_simd"].values()) > 0
    h_tbl = costs["hot_simd"] if simd else costs["hot_scalar"]
    fits.sort(key=lambda i: -HOT_KEYS[keys[i]])

    def perfect_cost(n, packed, tbl=costs["hot_scalar"]):
        return lookup_costs.by_bits(tbl if packed else costs["hashed_scalar"], _packed_bits(n))

    best_k, best_gain, P, trace = 0, 0.0, 0.0, []
    hot_packed = True
    long_rest = sum(1 for kk in keys if len(kk) > 7)     # (keys of more than 7 bytes outside the top k)
    for k in range(1, min(len(fits), MAX_HOT, len(keys) - 1) + 1):
        key = keys[fits[k - 1]]
        P += HOT_KEYS[key]
        if len(key) > 7:
            hot_packed = False
            long_rest -= 1
        n_rest = len(keys) - k
        m = perfect_cost(n_rest, long_rest == 0) if n_rest <= MAX_PERFECT \
            else lookup_costs.at(costs["hashset"], n_rest)
        h = perfect_cost(k, True, h_tbl) if hot_packed else perfect_cost(k, False)
        gain = P * m - h
        trace.append((k, round(P, 4), round(h, 3), round(m, 3), round(gain, 3)))
        if gain > best_gain + 1e-9:
            best_k, best_gain = k, gain
    DECISIONS.append({"keys": len(keys), "hinted_fit": len(fits), "batched": bool(batched), "chosen": best_k,
                      "share": round(sum(HOT_KEYS[keys[i]] for i in fits[:best_k]), 4),
                      "gain_ns": round(best_gain, 3), "trace": trace})
    return fits[:best_k]


def build_bloom(keys):
    """builtin::phf::Filtered's filter: 1024 64-bit blocks, two bits of one block per key, from
    builtin::phf::bloom_hash(first 8 bytes, little-endian and zero-padded; length)."""
    bf = [0] * 1024
    for k in keys:
        x = int.from_bytes(k[:8].ljust(8, b"\0"), "little")
        h = ((x ^ ((len(k) * 0x9E3779B97F4A7C15) & _MASK)) * 0xD6E8FEB86659FD93) & _MASK
        h ^= h >> 32
        bf[(h >> 54) & 1023] |= (1 << (h & 63)) | (1 << ((h >> 6) & 63))
    return bf


def _bloom_enabled():
    import hipy.opt
    return "bloom" not in hipy.opt.DISABLED


def build_table(keys, values, bloom=False, batched=False):
    """The table description cppbackend emits (see its ir.Constant case), or None. `batched`: the
    table is probed by batched lookups (filter_join_lookup); `bloom`: put a Bloom filter in front
    of its main table (or of the table behind its hot tier)."""
    def filtered(t, ks):
        if t is None or not bloom:
            return t
        return {"kind": "filtered", "inner": t, "bloom": build_bloom(ks), "keys": ks, "values": None}
    # (the hot tier is a perfect hash table -- packed, which the batched lookups probe 8 keys at a
    # time, if its keys are at most 7 bytes; if no collision-free multiplier is found for the chosen
    # keys, the ones with the smallest shares are dropped until one is)
    hot = choose_hot(keys, batched)
    while hot:
        hot_set = set(hot)
        cold = [i for i in range(len(keys)) if i not in hot_set]
        pick = lambda idx: ([keys[i] for i in idx], None if values is None else [values[i] for i in idx])
        t_hot, t_cold = _build_one(*pick(hot)), _build_one(*pick(cold))
        if t_hot is not None and t_cold is not None and t_hot["kind"] in ("packed", "hashed", "hashset"):
            return {"kind": "tiered", "hot": t_hot, "cold": filtered(t_cold, pick(cold)[0]), "keys": keys, "values": values}
        hot = hot[:len(hot) * 3 // 4] if len(hot) > MIN_HOT else []
    t = filtered(_build_one(keys, values), keys)
    # (a plain hash set -- no packed table, no hot tier, no Bloom filter -- is what the constant
    # already is: nothing to specialize, and the code stays the step before's)
    return None if t is not None and t["kind"] == "hashset" else t


def _perfect_hash_enabled():
    import hipy.opt
    return "perfect_hash" not in hipy.opt.DISABLED


def _build_one(keys, values):
    if not _perfect_hash_enabled():
        # (the progressive measurement's step before perfect hashing: an ordinary hash set)
        return {"kind": "hashset", "keys": keys, "values": values}
    found = build_perfect(keys)
    if found is not None:
        m, bits, packed = found
        slots = [None] * (1 << bits)
        for i, k in enumerate(keys):
            slots[((perfect_word(k, packed) * m) & _MASK) >> (64 - bits)] = i
        return {"kind": "packed" if packed else "hashed", "mul": m, "bits": bits,
                "maxlen": max(len(k) for k in keys), "slots": slots, "keys": keys, "values": values}
    # (more than MAX_PERFECT keys, or no collision-free multiplier: an ordinary hash set)
    return {"kind": "hashset", "keys": keys, "values": values}


ENABLED = True


def apply(module: ir.Module):
    if not ENABLED:
        return module
    idx = _ModuleIndex.build(module)
    tables = {}
    for fn in module.block.ops:
        for op in _all_ops(fn.body):
            cand = _candidate(op)
            if cand is None or not _is_read_only(op.result, idx, set()):
                continue
            # one table per distinct literal, however often it was traced (a module-level set is
            # one ir.Constant per reference, e.g. per inlined call)
            # (a set probed by batched lookups: with a Bloom filter in front, if large enough)
            batched = any(isinstance(u, ir.CallBuiltin) and u.name in _BATCHED for u in idx.uses_by_value.get(op.result, []))
            # (a Bloom filter in front of a large set: tested 8 keys at a time by batched lookups,
            # one key at a time otherwise -- only filterstopwords' 3,881 words reach MIN_BLOOM)
            bloom = cand[1] is None and len(cand[0]) >= MIN_BLOOM and _bloom_enabled()
            key = (tuple(cand[0]), None if cand[1] is None else tuple(map(repr, cand[1])),
                   str(getattr(op.result.type, "val_type", None)), bloom, batched)
            if key not in tables:
                tables[key] = build_table(*cand, bloom=bloom, batched=batched)
                if tables[key] is not None:
                    tables[key]["val_type"] = None if cand[1] is None else op.result.type.val_type
            if tables[key] is not None:
                _apply(op.result, idx, tables[key], set())
    return module
