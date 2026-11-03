# ---------------------------------------------------------------------
# Read-only records by reference.
#
# Two kinds of record only ever carry values *into* a call that happens right away and does not
# keep them:
#
#   * the read-only-input record of a loop (`list.iter`, `json.list_iter`, `range.iter`, ... --
#     args[1], see Context._for): the loop body function reads it on every iteration and never
#     stores it;
#   * the closure of a try/except body (Context._try): `try_except` calls the body once, directly.
#
# Built as `std::make_tuple(a, b, ...)`, such a record *copies* every string (and bumps every
# ref_ptr) it holds -- for a UDF's try/except that is a copy of the whole input text on every
# row, for nothing: the values are still there, in the enclosing function, for as long as the
# call runs. This pass marks those records `by_ref` (a C++ `std::tuple<const T&...>` built with
# std::forward_as_tuple, see cppbackend's generate_type/MakeRecord), retypes the parameter that
# receives them to match, and pins their members against move-on-last-use (a member moved away
# while the record still refers to it would leave the callee reading an empty string). It also
# marks the FunctionRefs `try_except` calls directly, so the backend does not build an unused
# builtin::bound_fn (another copy of the closure) for them.
#
# A record qualifies only if *every* use of it is one of those (or it is a member of another
# record that qualifies), and the function receiving it is referenced from that one place only
# -- anything else (a record returned, stored in a list, merged through an if/else, a function
# shared by two call sites) is left exactly as it was.
# ---------------------------------------------------------------------
from hipy import ir

# loop builtin -> positions of its loop functions (each takes the read-only record as args[0])
# and of the read-only record itself
_LOOPS = {
    "list.iter": ((0,), 1), "scalar.string.iter": ((0,), 1), "json.list_iter": ((0,), 1),
    "json.dict_iter_keys": ((0,), 1), "json.dict_iter_values": ((0,), 1), "json.dict_iter_items": ((0,), 1),
    "dict.iter_keys": ((0,), 1), "dict.iter_items": ((0,), 1), "range.iter": ((0,), 1),
    "while.iter": ((0, 1), 2),
    "scalar.string.split.iter": ((0,), 1), "scalar.string.split_whitespace.iter": ((0,), 1),
    "re.findall_group1.iter": ((0,), 1), "dict.top_n_keys_by_value.iter": ((0,), 1),
    "itertools.combinations.iter": ((0,), 1),
    "scalar.string.split.filter_join": ((0,), 1), "scalar.string.split_whitespace.filter_join": ((0,), 1),
}
_DIRECT_CALLERS = {"try_except"}    # call the function by name with its closure (see generate_builtin's call())


def _all_ops(block):
    for op in block.ops:
        yield op
        for nested in op.get_nested_blocks():
            yield from _all_ops(nested)


def apply(module: ir.Module):
    uses = {}
    fnrefs_of = {}
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for op in _all_ops(fn.body):
            if not op.get_nested_blocks():
                # (an ir.IfElse also lists what its branches use; those uses are counted where they
                # happen, inside the branches)
                for v in op.get_used_values():
                    uses.setdefault(v, []).append(op)
            if isinstance(op, ir.FunctionRef):
                fnrefs_of.setdefault(op.func, []).append(op)

    def sole_fnref(v, consumer):
        """The FunctionRef producing `v`, if `consumer` is its only use and its function is not
        referenced anywhere else."""
        p = v.producer
        if not isinstance(p, ir.FunctionRef) or uses.get(v, []) != [consumer] or len(fnrefs_of.get(p.func, [])) != 1:
            return None
        return p

    records = [op for fn in module.block.ops if isinstance(fn, ir.Function)
               for op in _all_ops(fn.body) if isinstance(op, ir.MakeRecord)]

    # receivers[record op] = [(function, parameter position)], for the records whose every use
    # is a loop's read-only input or a directly called closure
    receivers = {}
    direct_fnrefs = {}
    for rec in records:
        r = rec.result
        ok, recv, direct = bool(uses.get(r)), [], []
        for use in uses.get(r, []):
            if isinstance(use, ir.CallBuiltin) and use.name in _LOOPS:
                fn_positions, ro_pos = _LOOPS[use.name]
                if len(use.args) <= ro_pos or use.args[ro_pos] is not r or use.args.count(r) != 1:
                    ok = False
                    break
                for pos in fn_positions:
                    ref = sole_fnref(use.args[pos], use) if use.name != "while.iter" else (
                        use.args[pos].producer if isinstance(use.args[pos].producer, ir.FunctionRef)
                        and len(fnrefs_of.get(use.args[pos].producer.func, [])) == 1 else None)
                    if ref is None or ref.closure is not None or not ref.func.args:
                        ok = False
                        break
                    recv.append((ref.func, 0))
                if not ok:
                    break
            elif isinstance(use, ir.FunctionRef) and use.closure is r:
                ref_uses = uses.get(use.result, [])
                if not ref_uses or not all(isinstance(u, ir.CallBuiltin) and u.name in _DIRECT_CALLERS
                                           for u in ref_uses) or len(fnrefs_of.get(use.func, [])) != 1:
                    ok = False
                    break
                recv.append((use.func, len(use.func.args) - 1))
                direct.append(use)
            elif isinstance(use, ir.MakeRecord):
                pass    # decided below: only if that record qualifies too
            else:
                ok = False
                break
        if ok:
            receivers[rec] = recv
            direct_fnrefs[rec] = direct

    # a record that is a member of another record qualifies only if that one does
    changed = True
    while changed:
        changed = False
        for rec in list(receivers):
            for use in uses.get(rec.result, []):
                if isinstance(use, ir.MakeRecord) and use not in receivers:
                    del receivers[rec]
                    changed = True
                    break

    # A FunctionRef with a closure that only try_except calls (by name, with the closure) needs no
    # builtin::bound_fn object, whatever the closure is.
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for op in _all_ops(fn.body):
            if isinstance(op, ir.FunctionRef) and op.closure is not None:
                ref_uses = uses.get(op.result, [])
                if ref_uses and all(isinstance(u, ir.CallBuiltin) and u.name in _DIRECT_CALLERS for u in ref_uses):
                    op._called_directly_only = True

    # Every qualifying record gets a fresh by-reference type object, shared with the parameter that
    # receives it. Member types are then taken from the members' *current* types -- a member may
    # itself be such a record, or a parameter just retyped (a try body's closure read inside one of
    # its loops) -- until nothing changes: each `const T&` must name exactly the C++ type of the
    # value it refers to, or it would bind to a converted temporary instead.
    # The value a record member refers to, as its producing op has it. Tracing can leave an op
    # using a *copy* of an SSAValue (equal to it: same id, see ir.SSAValue.__eq__) whose type
    # object later passes do not update -- escape_analysis unboxes the produced value's list, not
    # the copy's -- and a `const T&` must name the type the C++ variable actually has.
    produced = {}
    for fn in module.block.ops:
        if isinstance(fn, ir.Function):
            for a in fn.args:
                produced[a] = a
            for op in _all_ops(fn.body):
                for v in op.get_produced_values():
                    produced[v] = v

    def real(v):
        return produced.get(v, v)

    for rec in receivers:
        t = ir.RecordType(list(rec.result.type.members))
        t.by_ref = True
        rec.result.type = t
        for v in rec.values.values():
            v.pinned_by_view = True     # (no std::move away from under the reference)
            real(v).pinned_by_view = True
        for func, pos in receivers[rec]:
            func.args[pos].type = t
            func.arg_types[pos] = t
        for ref in direct_fnrefs[rec]:
            ref.return_type.closure_type = t
            ref._called_directly_only = True

    changed = True
    while changed:
        changed = False
        for rec in receivers:
            members = [(name, real(rec.values[name]).type) for name, _ in rec.result.type.members]
            if any(a[1] is not b[1] for a, b in zip(members, rec.result.type.members)):
                rec.result.type.members[:] = members
                changed = True
        # a field read out of a record has the field's type (a record field read inside a loop or
        # try body from its by-reference parameter, in particular)
        for fn in module.block.ops:
            if not isinstance(fn, ir.Function):
                continue
            for op in _all_ops(fn.body):
                if isinstance(op, ir.RecordGet) and isinstance(op.record.type, ir.RecordType):
                    mt = op.record.type.member_type(op.member)
                    if isinstance(mt, ir.RecordType) and op.result.type is not mt:
                        op.result.type = mt
                        changed = True
    return module
