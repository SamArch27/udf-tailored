# --- Analysis-only pass: unboxing candidates. --------------------------
#
# Every list/dict/set value HiPy generates is `ref_ptr<container>` --
# heap-allocated, non-atomically refcounted (see builtin_commons.h). That
# representation exists to give Python's reference/aliasing semantics
# (`y = x` makes `y` and `x` the same object; mutating one is visible
# through the other), which in general requires a value to live behind a
# shareable pointer. But not every such value is *actually* ever shared:
# plenty of list/dict/set values created inside a function are read,
# mutated and consumed entirely within that function and never escape it
# at all -- for those, the heap allocation and refcounting exist only to
# support an aliasing possibility that never happens.
#
# This module does not change any code generation. hipy/cppbackend has no
# notion of an "unboxed" (plain stack-local, non-refcounted) storage kind
# for a list/dict/set value yet -- every op that touches one (creation,
# append, sort, iteration-as-source, and critically the read-only-input
# record packing used everywhere to hand a value into a loop body by
# reference) would need a second codegen path aware of it, and the
# read-only-input record's generated C++ tuple type would need to hold a
# real reference (`std::vector<T>&`) instead of a `ref_ptr<...>` member
# for an unboxed field. That is real, separate follow-up work. What this
# pass gives first is the *proof*: which values are provably safe to
# unbox, so that follow-up work's payoff can be measured concretely
# before it's undertaken, rather than guessed at.
#
# --- The soundness condition -------------------------------------------
#
# A container value V (produced by list.create/dict.create/set.create,
# a bulk-produce builtin, or a hoisted constant set/frozenset/dict literal
# within some function) is a candidate iff every use of V, anywhere in
# the module, is one of:
#
#   1. The "container" argument of a small whitelisted set of builtins
#      that are known (from their C++ implementations) to only read or
#      mutate V in place for the duration of the call, never stash a
#      reference to it anywhere that outlives the call -- list.append,
#      list.sort, dict.set, set.insert, etc. (_SAFE_CONTAINER_ARG). Using
#      V as any *other* argument of one of these (e.g. as the *element*
#      being appended into some other container) is an escape, not a
#      safe use -- V would become reachable through that other
#      container, which may itself outlive this function.
#
#   2. The source (last) argument of a list.iter-family call -- pure
#      read-only element-by-element iteration.
#
#   3. Packed into a MakeRecord whose result is used *only* as the
#      read-only-input-record argument of a list.iter-family call, and
#      whose corresponding loop function, when the same field is read
#      back out via RecordGet inside the loop body, treats *that* value
#      the same way recursively. This is HiPy's standard "hand a value
#      into a loop by reference" idiom (see list_patterns.py's own
#      docstring) -- recursing through it is what lets this pass see
#      through, say, `result = []; for x in src: result.append(x)`
#      rather than bailing out the moment `result` is packed into
#      loop_fn's read-only-input record.
#
# Anything else -- a Return, an argument to ir.Call (a real function call
# to code this pass doesn't inspect), being stored as an *element* inside
# another container, or any builtin not on the whitelist -- disqualifies
# V: this pass cannot prove no second reference is ever created, so it
# conservatively leaves V boxed.
#
# Note this is a purely intra-function, non-recursive-into-arbitrary-calls
# analysis (scope (1) of the escape-analysis roadmap) -- a value passed
# into an ir.Call'd helper is never a candidate here, even if that helper
# provably wouldn't retain it either. Extending across simple helper
# calls is future work (scope (2)).
import hipy.ir as ir
from dataclasses import dataclass, field
from typing import Dict, List, Set

_CONTAINER_CREATE = {"list.create", "dict.create", "set.create"}

# Builtins that return a *fully populated* container in one call (as
# opposed to _CONTAINER_CREATE's empty-then-filled-via-append/insert/set
# shape) -- e.g. str.split() or json.loads() building and returning a
# whole list/dict at once. Escaping is a property of how the *result* is
# used afterward, not of how it was produced, so the same soundness
# argument (_is_safe below) applies to these unchanged; they're kept in
# a separate set purely because find_unboxing_candidates' `len(op.args)
# == 0` sanity check (which only makes sense for the empty-container
# ops) doesn't apply to them -- these all take real arguments (the
# string being split, the JSON text, ...). Each entry here needs a
# matching boxed=False codegen path in cppbackend/__init__.py's
# generate_builtin *and* an "_into" variant in cppbackend/builtin.h
# that fills a caller-owned container instead of always heap-allocating
# one -- see e.g. builtin::string::split_into.
_BULK_CONTAINER_PRODUCE = {
    "scalar.string.split", "scalar.string.split_whitespace",
    "set.to_list", "dict.top_n_keys_by_value",
    "json.loads_list_str", "json.loads_dict_str_str",
    "json.loads_list_dict_str_str", "json.loads_list_list_str",
    "re.findall_group1",
    "set.intersect", "set.union",
}

_ITER_FAMILY = {"list.iter", "dict.iter_keys", "dict.iter_items", "scalar.string.iter",
                "json.list_iter", "json.dict_iter_keys", "json.dict_iter_values", "json.dict_iter_items"}

# builtin name -> set of argument indices at which a container-typed
# value may appear safely (it is only read or mutated in place there).
# Any use at a different argument index of one of these builtins, or any
# use as an argument of a builtin not listed here, disqualifies the
# value.
_SAFE_CONTAINER_ARG = {
    "list.append": {0},
    "list.sort": {0},
    "list.length": {0},
    "list.at": {0},
    "list.set": {0},
    "dict.set": {0},
    "dict.get": {0},
    "dict.length": {0},
    "dict.contains": {0},
    "dict.top_n_keys_by_value": {0},
    "set.insert": {0},
    "set.contains": {0},
    "set.length": {0},
    "set.from_list": {0},
    "set.to_list": {0},
    "set.union": {0, 1},
    "set.intersect": {0, 1},
}


def _is_container_type(t) -> bool:
    return isinstance(t, (ir.ListType, ir.DictType, ir.SetType))


def _all_ops(block: ir.Block):
    for op in block.ops:
        yield op
        for nb in op.get_nested_blocks():
            yield from _all_ops(nb)


@dataclass
class _ModuleIndex:
    # every op in the module, and which function it belongs to, so uses
    # of a value can be looked up without re-scanning the whole module
    # per candidate.
    uses_by_value: Dict[ir.SSAValue, List[ir.Operation]] = field(default_factory=dict)

    @staticmethod
    def build(module: ir.Module) -> "_ModuleIndex":
        idx = _ModuleIndex()
        for fn in module.block.ops:
            for op in _all_ops(fn.body):
                for v in op.get_used_values():
                    idx.uses_by_value.setdefault(v, []).append(op)
        return idx


def _record_get_field(func: ir.Function, param: ir.SSAValue, member: str):
    """Find the (single) RecordGet inside `func`'s body that extracts
    `member` from `param`, if any -- this is how a loop function reads a
    value back out of its read-only-input record.

    Searches the whole body via `_all_ops`, including ops nested inside
    an ir.IfElse's ifBody/elseBody, not just `func.body.ops` itself --
    e.g. a filtering comprehension's `if cond: lst.append(...)` reads the
    captured list back out from inside that `if`'s body, never at the
    function's top level. A top-level-only scan (the original shape here)
    would silently miss that RecordGet: _is_safe would then wrongly treat
    the field as "never read at this depth" (vacuously safe) instead of
    checking its real, conditional use, and -- the bug this docstring was
    added to explain, found via test_list.py's test_list_compreshension --
    _apply_unboxing's mirroring recursive call would never reach it
    either, so the RecordGet's own result type would be left boxed=True
    even after _mark_boxed_false_along flips the *type-level* declaration
    of the very same field (a purely structural, ops-independent walk) to
    unboxed, producing a real vs. declared type mismatch (ref_ptr vs.
    stack_ptr) that fails to compile in generated C++."""
    for op in _all_ops(func.body):
        if isinstance(op, ir.RecordGet) and op.record == param and op.member == member:
            return op
    return None


def _ascend_record_chain(value: ir.SSAValue, op: "ir.MakeRecord", idx: _ModuleIndex):
    """`op` packs `value` into a record as one of its fields. In the
    common case, that record is exactly what a loop-threading
    CallBuiltin (list.iter/dict.iter_keys/...) takes as its read-only
    input or accumulator. But hipy/opt/list_patterns.py's loop fusion
    can also produce a record that is itself just one field of a
    *further*, outer record -- e.g. a Counter's underlying dict is
    first closed over as `record[val0: dict[str,int]]` (one field, the
    shape a single free variable's closure always takes), and when that
    closure is fused with a matching accumulator/closure from another
    loop being merged into it, list_patterns re-packs it again as e.g.
    `record[p: record[...other loop's own closure...], c: record[val0:
    dict[str,int]]]` before *that* combined record is what actually
    reaches the CallBuiltin. A single level of unwrapping (the shape
    this function generalizes) then finds `value`'s own record used by
    *another* MakeRecord, not the CallBuiltin -- and would incorrectly
    conclude the record's use doesn't match the expected shape at all.

    Ascends through as many such wrapping levels as actually exist,
    each one required (same as the base case) to have exactly one real
    use (see the IfElse-flattening comment below), until it reaches a
    record whose one real use is something other than a further
    MakeRecord. Returns `(levels, chain, final_record, consumer)`:
    `levels` is `[(make_record_op, field_key), ...]` from `op` itself
    (innermost -- what actually holds `value`) to the outermost
    wrapping MakeRecord; `chain` is just the field keys, outermost
    first (e.g. `["c", "val0"]`) -- the same order a chain of nested
    record_get ops inside a consuming loop function would apply them
    in; `final_record` is the SSAValue of the outermost record itself;
    `consumer` is that record's one real use (whatever it turns out to
    be -- the caller still has to check it's a matching CallBuiltin).
    Returns None if any level's record doesn't have exactly one real
    use, in which case the caller should treat `value` as unsafe.

    Callers needing to also *mutate* every level's record type in
    lockstep with this same traversal (_apply_unboxing) should re-walk
    `levels` themselves rather than trying to thread mutation through
    here -- this function is read-only by design so _is_safe can call
    it freely without any risk of mutating types before every use has
    actually been proven safe."""
    val_key = next((m for m, v in op.values.items() if v == value), None)
    if val_key is None:
        return None
    levels = [(op, val_key)]
    current_record = op.result
    while True:
        # Same IfElse-flattening bookkeeping artifact _is_safe's
        # top-level `continue` exists for (see its comment): when a
        # MakeRecord in this chain sits inside an if/else branch,
        # IfElse.get_used_values() registers the record as an extra,
        # non-independent "use" of itself at the enclosing IfElse,
        # alongside its one real consumer. Filtered out at every level,
        # not just the first, so a record built and threaded into a
        # loop entirely inside one branch still qualifies.
        uses = [u for u in idx.uses_by_value.get(current_record, []) if not isinstance(u, ir.IfElse)]
        if len(uses) != 1:
            return None
        consumer = uses[0]
        if not isinstance(consumer, ir.MakeRecord):
            chain = [key for (_, key) in reversed(levels)]
            return levels, chain, current_record, consumer
        outer_key = next((m for m, v in consumer.values.items() if v == current_record), None)
        if outer_key is None:
            return None
        levels.append((consumer, outer_key))
        current_record = consumer.result


def _is_safe(value: ir.SSAValue, idx: _ModuleIndex, seen: Set[ir.SSAValue]) -> bool:
    if value in seen:
        # A cycle can only arise from a shape this analysis doesn't
        # produce (it never recurses back to an already-visited value on
        # its own recursion path); treat defensively as unsafe rather
        # than infinite-loop.
        return False
    seen = seen | {value}

    for op in idx.uses_by_value.get(value, []):
        if isinstance(op, ir.IfElse):
            # _ModuleIndex.build walks _all_ops, which yields an IfElse
            # op *and* every op nested inside its ifBody/elseBody
            # separately -- so a value used by some op inside a branch
            # gets registered as a use of *that op* (checked normally,
            # below) *and*, via IfElse.get_used_values()'s own
            # flattening of both branches, as a use of the IfElse op
            # itself. That second registration is a pure bookkeeping
            # artifact of the flattening, not a real, independent use
            # this pass needs to reason about on its own: a
            # container-typed value (the only kind ever checked here --
            # see _is_container_type) is never itself a legitimate
            # if-condition, so the only way it can end up "used" at the
            # IfElse's own position is exactly this artifact. Skipping
            # it here is what makes a value produced *and* consumed
            # entirely inside one branch (e.g. `project.split("::")[2]`
            # inside `if project: ...`) reachable as a genuine unboxing
            # candidate at all -- without this, the mere presence of an
            # enclosing if/else around a value's real (and otherwise
            # perfectly safe) uses would always disqualify it.
            continue
        if isinstance(op, ir.CallBuiltin):
            safe_positions = _SAFE_CONTAINER_ARG.get(op.name)
            if op.name in _ITER_FAMILY and len(op.args) >= 1 and op.args[-1] == value:
                continue
            if safe_positions is not None and any(op.args[i] == value for i in safe_positions
                                                    if i < len(op.args)):
                # also make sure `value` doesn't *additionally* appear at
                # some other, unsafe position of this same call (e.g.
                # list.append(value, value) -- pathological, but check).
                other_positions = [i for i, a in enumerate(op.args) if a == value]
                if all(i in safe_positions for i in other_positions):
                    continue
            return False
        elif isinstance(op, ir.MakeRecord):
            # _ascend_record_chain handles both the common one-level
            # case (value packed directly into the record threaded into
            # the loop) and the nested case (that record is itself just
            # one field of a further, outer record -- see its own
            # docstring for why that shape arises and an example).
            ascended = _ascend_record_chain(value, op, idx)
            if ascended is None:
                return False
            levels, chain, final_record, consumer = ascended
            match consumer:
                case ir.CallBuiltin(name=p_name, args=[func_ref, ro, *_rest]) if (
                        p_name in _ITER_FAMILY and ro == final_record):
                    pass
                case _:
                    return False
            match func_ref.producer:
                case ir.FunctionRef(func=loop_func, closure=None):
                    pass
                case _:
                    return False
            # Walk the same chain of field names (outermost first, e.g.
            # ["c", "val0"]) down into the loop function's own
            # read-only-input parameter, mirroring the nested record_get
            # chain the loop function's own body actually contains, to
            # find the real value read back out for `value`.
            param = loop_func.args[0]
            field_get = None
            for key in chain:
                field_get = _record_get_field(loop_func, param, key)
                if field_get is None:
                    break
                param = field_get.result
            if field_get is None:
                # the field is never even read (at this depth) inside
                # the loop -- vacuously safe as far as *this* record
                # packing goes.
                continue
            if not _is_safe(param, idx, seen):
                return False
        else:
            return False
    return True


def _mark_unboxed(value: ir.SSAValue):
    # `value.type` is whichever ListType/DictType/SetType *instance*
    # tracing happened to construct for this particular occurrence --
    # HiPy's tracer calls a HiPy-level type's .ir_type() fresh at every
    # site that needs an ir.Type (see hipy/context.py's `record_type`
    # helper inside Context._for), so the read-only-input record's field
    # type, the loop function's parameter type, and the RecordGet that
    # reads the field back out are each their *own*, separately
    # constructed (if structurally identical) type object -- never the
    # same Python object as `value.type` itself. There is therefore
    # nothing to gain from trying to share one mutated object across
    # sites: _apply_unboxing instead mutates every site's own type object
    # in place, one at a time, as it walks the exact same chain
    # find_unboxing_candidates already proved safe.
    value.type.boxed = False


def _mark_boxed_false_along(record_type, path):
    """`record_type` is a record ir.Type; `path` is a list of field
    names, starting with a field of `record_type` itself, each next one
    a field of the *previous* field's own (record) type -- i.e. a
    concrete member-access path, one hop per record level, ending at
    the actual container. Descends it and sets `.boxed = False` on the
    final (container) type reached.

    Used for the multi-level case _ascend_record_chain's docstring
    describes: `record_type` is one level's own record type (e.g. the
    loop function's read-only-input parameter type, or one
    MakeRecord's res_type further down the chain), and `path` is that
    level's own chain of field names down to the container -- never
    just the single field name a one-level record would need, which is
    why this exists as its own helper rather than inlining a single
    `for m, t in record_type.members: if m == key: t.boxed = False`
    (the pre-nesting shape) at each of _apply_unboxing's several call
    sites."""
    t = record_type
    for i, key in enumerate(path):
        member_type = next((mt for m, mt in t.members if m == key), None)
        if member_type is None:
            return
        if i == len(path) - 1:
            member_type.boxed = False
        else:
            t = member_type


def _apply_unboxing(value: ir.SSAValue, idx: _ModuleIndex, seen: Set[ir.SSAValue]):
    """Mirrors _is_safe's traversal exactly, but mutates `.boxed = False`
    on every type occurrence it walks through instead of just checking
    safety. Must only be called on a `value` _is_safe has already
    returned True for -- it does not re-verify anything itself."""
    seen = seen | {value}
    _mark_unboxed(value)
    if isinstance(value.producer, ir.RecordGet):
        # Mirror image of the ordinary case, which only ever mutates
        # type occurrences *downstream* of `value`: a
        # json.parse_dispatch field (see _is_container_producer's own
        # RecordGet case) instead needs its *source* record's own
        # declared member type marked too -- `value.type` (just mutated
        # above) is this specific RecordGet's own, separately
        # constructed type instance (per _mark_unboxed's docstring),
        # never the same object as the member type
        # hipy/cppbackend/__init__.py's "json.parse_dispatch" codegen
        # case reads off `op.result.type.members` to decide each
        # field's declaration -- so that one needs mutating
        # independently, exactly like every other multi-instance type
        # occurrence in this module.
        get_op = value.producer
        record_producer = get_op.record.producer
        if isinstance(record_producer, ir.CallBuiltin) and record_producer.name == "json.parse_dispatch":
            for m, t in record_producer.result.type.members:
                if m == get_op.member:
                    t.boxed = False
    for op in idx.uses_by_value.get(value, []):
        if isinstance(op, ir.MakeRecord):
            # _is_safe already proved this call succeeds (returns
            # non-None) for the exact same (value, op, idx) -- mirror
            # its ascent exactly rather than re-deriving it by hand, so
            # the two can never silently drift apart. See
            # _ascend_record_chain's own docstring for what `levels`
            # (innermost record first) and `chain` (outermost field key
            # first) mean.
            levels, chain, final_record, consumer = _ascend_record_chain(value, op, idx)
            # Mutate every level's own record type in turn: level i's
            # record holds, at its own field `levels[i][1]`, either the
            # actual container (i == 0, the base case the old code
            # handled) or a further nested record type wrapping levels
            # 0..i-1 -- structurally identical to but never the same
            # Python object as level (i-1)'s own res_type (see
            # _mark_unboxed's docstring on why tracing never shares type
            # instances across sites), so each level needs its own
            # descent down to the same leaf, one field lookup per level
            # below it.
            for i, (make_record_op, _) in enumerate(levels):
                path = [levels[j][1] for j in range(i, -1, -1)]
                _mark_boxed_false_along(make_record_op.res_type, path)
            func_ref = consumer.args[0]
            loop_func = func_ref.producer.func
            # The loop function's own read-only-input parameter type
            # mirrors the *outermost* level's record type the same way
            # (a separate instance, same structure), so it takes the
            # full outermost-first `chain` rather than one level's path.
            _mark_boxed_false_along(loop_func.args[0].type, chain)
            param = loop_func.args[0]
            field_get = None
            for key in chain:
                field_get = _record_get_field(loop_func, param, key)
                if field_get is None:
                    break
                param = field_get.result
            if field_get is not None:
                _apply_unboxing(param, idx, seen)
        # CallBuiltin uses need no type-side update: _SAFE_CONTAINER_ARG
        # positions and the iter-family source position both just take
        # the value's already-mutated type as-is (generate_type/
        # generate_param_type read it fresh from the value every time).


def apply_unboxing(module: ir.Module):
    """Finds every safe unboxing candidate (find_unboxing_candidates) and
    mutates its type, and every other type occurrence in its record/loop
    threading chain, to `boxed=False` in place. Must run *after* every
    other pass that matches on record/function shapes is done (list_patterns,
    inline, array_patterns, dead-code/dead-symbol elimination) -- boxed vs.
    unboxed are deliberately distinct C++ types (see ir.py's ListType/
    DictType/SetType boxed field), so flipping one mid-pipeline would
    make an already-built record/function-signature type stop matching
    the type another still-boxed reference to the same logical shape
    carries, which every other pass's structural type-equality checks
    assume can't happen. Purely a type-annotation change -- no ops are
    added, removed, or moved -- so cppbackend is the only thing that acts
    differently afterward (see hipy/cppbackend/__init__.py's boxed checks
    and builtin_commons.h's stack_ptr)."""
    idx = _ModuleIndex.build(module)
    candidates = find_unboxing_candidates(module)
    for ops in candidates.values():
        for op in ops:
            _apply_unboxing(op.result, idx, set())
    return module


def _is_container_producer(op) -> bool:
    if isinstance(op, ir.Constant) and _is_container_type(op.result.type):
        # A constant-foldable set/frozenset/dict literal (see
        # cppbackend/__init__.py's generate_op -- these are hoisted to a
        # single process-lifetime C++ global, built once). The soundness
        # argument below ("no second reference to this value is ever
        # created") applies identically here: the global's *storage*
        # already has process lifetime regardless of boxed vs unboxed --
        # unboxing only removes the ref_ptr's shared-ownership/refcount
        # machinery around a pointer to that one physical object, which
        # is pure overhead when (as _is_safe verifies) nothing ever holds
        # a second, independent reference to it.
        return isinstance(op.v, (set, frozenset, dict))
    if isinstance(op, ir.RecordGet) and _is_container_type(op.result.type):
        # A container-typed field read straight out of a
        # "json.parse_dispatch" result -- see hipy/cppbackend/
        # __init__.py's own codegen case for that builtin. Unlike every
        # other candidate here, this value isn't produced by its own
        # *.create/bulk-produce CallBuiltin at all: json.parse_dispatch
        # builds its whole result tuple (idx + one field per candidate
        # shape) from a single simdjson DOM parse, entirely inside
        # one already-atomic codegen block, and this RecordGet just
        # extracts one of those fields back out -- but the soundness
        # condition below only cares how a value is *used* afterward,
        # never how it was produced, so that's not actually a
        # different case as far as _is_safe is concerned. Exactly one
        # such RecordGet is ever emitted per field, unconditionally, at
        # the point hipy.internal_values._named_tuple.NamedTupleType's
        # own `construct` unpacks the whole tuple (see its docstring) --
        # never re-emitted per later Python-level attribute read -- so
        # there's no risk of two independent RecordGets for the same
        # field disagreeing about whether it's safe.
        producer = op.record.producer
        return isinstance(producer, ir.CallBuiltin) and producer.name == "json.parse_dispatch"
    if not isinstance(op, ir.CallBuiltin) or not _is_container_type(op.result.type):
        return False
    if op.name in _CONTAINER_CREATE:
        # The empty-then-filled-via-append/insert/set shape only makes
        # sense with no arguments; a same-named builtin called with args
        # would be a different, unrelated thing (there isn't one today,
        # but this keeps the two categories cleanly separated).
        return len(op.args) == 0
    return op.name in _BULK_CONTAINER_PRODUCE


def find_unboxing_candidates(module: ir.Module):
    """Returns {function_name: [ir.CallBuiltin (the *.create/bulk-produce
    op)]} for every container-creating or container-bulk-producing op in
    the module whose result is provably never aliased beyond the
    function that creates it, per the soundness condition above.
    Read-only, makes no changes to `module`.

    Walks every op reachable from `fn.body` via `_all_ops` -- i.e.
    including ops nested inside an ir.IfElse's ifBody/elseBody, not just
    `fn.body.ops` itself -- so a producer sitting inside a branch (e.g.
    `project.split("::")` inside `if project: ...`) is considered too.
    This is sound for the same reason _ModuleIndex.build already indexes
    uses the same way: _is_safe only ever asks "where is this value
    *used*", never "where was it *produced*", so nothing about its
    soundness argument assumed a top-level producer -- that assumption
    only lived in this function's own scan, now removed."""
    idx = _ModuleIndex.build(module)
    results = {}
    for fn in module.block.ops:
        candidates = []
        for op in _all_ops(fn.body):
            if _is_container_producer(op):
                if _is_safe(op.result, idx, set()):
                    candidates.append(op)
        if candidates:
            results[fn.name] = candidates
    return results


def report(module: ir.Module) -> str:
    candidates = find_unboxing_candidates(module)
    total_creates = sum(
        1 for fn in module.block.ops for op in _all_ops(fn.body)
        if _is_container_producer(op)
    )
    total_candidates = sum(len(v) for v in candidates.values())
    lines = [f"{total_candidates}/{total_creates} container allocations are unboxing candidates"]
    for fn_name, ops in candidates.items():
        for op in ops:
            lines.append(f"  {fn_name}: {op.result} : {op.result.type}")
    return "\n".join(lines)