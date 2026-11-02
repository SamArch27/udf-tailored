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
#   * packed: every key is at most 7 bytes. A key is packed into one 64-bit word (its bytes,
#     little-endian, and its length in the top byte), and a single multiplier M is searched for
#     such that (k * M) >> (64 - b) is collision-free over the keys, with 2^b >= n slots. A
#     lookup is: a length check, one load of the probe's own bytes, one multiply, one compare.
#     converttoeuro's 12 currency codes take this form (16 slots).
#   * hashed (PTHash-style two-level): any keys. A 64-bit hash of the bytes picks a bucket;
#     each bucket stores a "pilot" found here such that mix(h ^ pilot * C) lands every key of
#     the bucket on a free slot. A lookup is: hash, one pilot load, one mix, one length + byte
#     compare. Used for larger or longer key sets (filterstopwords' 3,881 words).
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

_LOOKUP_ARG = {"dict.get": 0, "dict.contains": 0, "set.contains": 0}
_MASK = (1 << 64) - 1
_PILOT_MUL = 0x9E3779B97F4A7C15


def _mix(x):
    x &= _MASK
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _MASK
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _MASK
    x ^= x >> 31
    return x


def hash_bytes(b: bytes) -> int:
    """builtin::phf::hash_bytes: FNV-1a over the bytes, finalized with splitmix64's mix."""
    h = 0xCBF29CE484222325
    for c in b:
        h = ((h ^ c) * 0x100000001B3) & _MASK
    return _mix(h ^ len(b))


def pack7(b: bytes) -> int:
    """builtin::phf::pack7: up to 7 bytes, little-endian, the length in the top byte."""
    return int.from_bytes(b, "little") | (len(b) << 56)


def build_packed(keys):
    """(multiplier, bits) with (pack7(k) * M) >> (64 - bits) collision-free, or None."""
    packed = [pack7(k) for k in keys]
    n = len(packed)
    lo = max(1, (n - 1).bit_length())
    rng = random.Random(0x5EED)
    for bits in range(lo, lo + 4):
        shift = 64 - bits
        for _ in range(20000):
            m = rng.getrandbits(64) | 1
            if len({((k * m) & _MASK) >> shift for k in packed}) == n:
                return m, bits
    return None


def build_hashed(keys):
    """(bucket_bits, slot_bits, pilots, slot_of_key) for the two-level table."""
    n = len(keys)
    hashes = [hash_bytes(k) for k in keys]
    for extra in range(0, 3):
        slot_bits = max(1, (int(n * 1.15) - 1).bit_length()) + extra
        mask = (1 << slot_bits) - 1
        bucket_bits = max(0, (max(1, n // 4) - 1).bit_length())
        buckets = [[] for _ in range(1 << bucket_bits)]
        for i, h in enumerate(hashes):
            buckets[h >> (64 - bucket_bits) if bucket_bits else 0].append(i)
        taken = [False] * (1 << slot_bits)
        pilots = [0] * (1 << bucket_bits)
        slot_of = [0] * n
        ok = True
        for b in sorted(range(len(buckets)), key=lambda b: -len(buckets[b])):
            members = buckets[b]
            if not members:
                continue
            for p in range(1 << 16):
                pm = (p * _PILOT_MUL) & _MASK
                slots = [_mix(hashes[i] ^ pm) & mask for i in members]
                if len(set(slots)) == len(slots) and not any(taken[s] for s in slots):
                    for i, s in zip(members, slots):
                        taken[s] = True
                        slot_of[i] = s
                    pilots[b] = p
                    break
            else:
                ok = False
                break
        if ok:
            return bucket_bits, slot_bits, pilots, slot_of
    return None


_LINE_HASH_ADD = 0x632BE59BD9B4E019


def probe16(b: bytes) -> bytes:
    """builtin::phf::LineTable's 16-byte entry / probe: the first 15 bytes, zero-padded, and the
    length (capped at 255) in byte 15."""
    head = b[:15]
    return head + bytes(15 - len(head)) + bytes([min(len(b), 255)])


def line_hash(p: bytes) -> int:
    """LineTable::hash16 of a probe."""
    lo = int.from_bytes(p[:8], "little")
    hi = int.from_bytes(p[8:], "little")
    h = ((lo ^ ((hi * _LINE_HASH_ADD) & _MASK)) * 0x9E3779B97F4A7C15) & _MASK
    return h ^ (h >> 32)


def line_place(h: int, pilot: int) -> int:
    """LineTable::place: the 64-bit value whose fastrange picks the line."""
    return ((h ^ ((pilot * 0xD6E8FEB86659FD93) & _MASK)) * 0xFF51AFD7ED558CCD) & _MASK


def build_lines(keys, load=0.85, ways=4):
    """(bucket_bits, nlines, pilots, entry_of_key) for the one-cache-line table, or None: every
    key's line holds at most `ways` keys. Like build_hashed, but a pilot only has to find lines
    with room left, so the lines can be filled to `load`."""
    if not keys or any(len(k) >= 255 for k in keys):
        return None
    n = len(keys)
    hashes = [line_hash(probe16(k)) for k in keys]
    bucket_bits = max(0, (max(1, n // ways) - 1).bit_length())
    buckets = [[] for _ in range(1 << bucket_bits)]
    for i, h in enumerate(hashes):
        buckets[h >> (64 - bucket_bits) if bucket_bits else 0].append(i)
    order = sorted(range(len(buckets)), key=lambda b: -len(buckets[b]))
    nlines = max(1, -(-n // int(ways * load)))
    for _attempt in range(8):
        fill = [0] * nlines
        pilots = [0] * len(buckets)
        line_of = [0] * n
        ok = True
        for b in order:
            members = buckets[b]
            if not members:
                continue
            for p in range(1 << 16):
                lines = [(line_place(hashes[i], p) * nlines) >> 64 for i in members]
                extra = {}
                for ln in lines:
                    extra[ln] = extra.get(ln, 0) + 1
                if all(fill[ln] + c <= ways for ln, c in extra.items()):
                    for i, ln in zip(members, lines):
                        line_of[i] = ln * ways + fill[ln]
                        fill[ln] += 1
                    pilots[b] = p
                    break
            else:
                ok = False
                break
        if ok:
            return bucket_bits, nlines, pilots, line_of
        nlines = int(nlines * 1.1) + 1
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


def build_table(keys, values):
    """The table description cppbackend emits (see its ir.Constant case), or None."""
    if all(len(k) <= 7 for k in keys) and len(keys) <= 4096:
        found = build_packed(keys)
        if found is not None:
            m, bits = found
            slots = [None] * (1 << bits)
            for i, k in enumerate(keys):
                slots[((pack7(k) * m) & _MASK) >> (64 - bits)] = i
            return {"kind": "packed", "mul": m, "bits": bits, "maxlen": max(len(k) for k in keys),
                    "slots": slots, "keys": keys, "values": values}
    found = build_lines(keys) if LINES else None
    if found is not None:
        bucket_bits, nlines, pilots, entry_of = found
        slots = [None] * (nlines * 4)
        for i, e in enumerate(entry_of):
            slots[e] = i
        return {"kind": "lines", "bucket_bits": bucket_bits, "nlines": nlines, "pilots": pilots,
                "slots": slots, "keys": keys, "values": values}
    found = build_hashed(keys)
    if found is None:
        return None
    bucket_bits, slot_bits, pilots, slot_of = found
    slots = [None] * (1 << slot_bits)
    for i, s in enumerate(slot_of):
        slots[s] = i
    return {"kind": "hashed", "bucket_bits": bucket_bits, "slot_bits": slot_bits, "pilots": pilots,
            "slots": slots, "keys": keys, "values": values}


ENABLED = True
LINES = True        # keys longer than 7 bytes: the one-cache-line table (else the PTHash-style one)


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
            key = (tuple(cand[0]), None if cand[1] is None else tuple(map(repr, cand[1])),
                   str(getattr(op.result.type, "val_type", None)))
            if key not in tables:
                tables[key] = build_table(*cand)
                if tables[key] is not None:
                    tables[key]["val_type"] = None if cand[1] is None else op.result.type.val_type
            if tables[key] is not None:
                _apply(op.result, idx, tables[key], set())
    return module
