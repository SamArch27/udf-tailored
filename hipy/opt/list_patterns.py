# Producer/consumer fusion for list-building loops (comprehensions,
# generator expressions, and equivalent explicit for-loops -- including
# ones with an `if` filter clause, e.g. `[x for x in src if cond(x)]`)
# whose result feeds straight into exactly one materializing consumer loop
# -- str.join, collections.Counter, json.dumps, set(...), etc. --
# eliminating the intermediate list entirely. See the module docstring in
# hipy/opt/__init__.py for where this sits in the default pipeline.
#
# --- Why this pattern is visible at the IR level at all ---
#
# `str.join`/`collections.Counter` (hipy/lib/builtins.py,
# hipy/lib/collections/__init__.py) are themselves @hipy.compiled_function
# functions containing their own `for` loop. HiPy *traces* (inlines)
# @hipy.compiled_function calls directly into the caller's IR at compile
# time rather than compiling them once and calling them via ir.Call, so
# their internal loop shows up as an ordinary, directly-adjacent
# `list.iter`-family CallBuiltin -- with no wrapper of any kind identifying
# it as "join" or "Counter". That makes the fusable shape a *generic,
# name-agnostic* IR pattern:
#
#   result = []                      # list.create
#   for x in src:                    # list.iter, loop_fn_A:
#       result.append(f(x))          #   record_get(ro,"valK") -> acc
#                                     #   ...compute f(x)...
#                                     #   list.append(acc, f(x))
#                                     #   return {}            (empty record)
#   <consumer>(..., result, ...)     # list.iter, loop_fn_B, source=result
#
# where the *only* uses of `result` (the list.create value) are (a) being
# packed into loop_fn_A's read-only-input record (so its mutating
# .append() calls are visible inside the loop) and (b) being the source
# argument of the very next list.iter-family call. That second use is
# exactly what "feeds straight into a single consumer" means here, and it
# is true regardless of what loop_fn_B actually does with each element
# (build a dict for Counter, concatenate a string for join, build another
# list, ...) -- so one rewrite handles all of them without knowing their
# names.
#
# --- What the rewrite does ---
#
# It builds one new per-element function that runs loop_fn_A's transform
# (everything except the record_get/list.append/return bookkeeping that
# only existed to maintain the now-eliminated intermediate list) and feeds
# the resulting value directly into loop_fn_B's body in place of loop_fn_B's
# own per-element parameter, then replaces the two original list.iter calls
# (plus the now-dead list.create/list.append/record-packing) with one
# list.iter call over loop_fn_A's original source, running the fused
# function. Dead code left behind (the old list.create, the old read-only
# record, the two original loop functions once nothing references them any
# more) is swept up by eliminate_dead_code/eliminate_dead_symbols, which run
# right after this pass in the default pipeline -- this pass only needs to
# stop referencing them, not clean them up itself.
import hipy.ir as ir
from hipy.opt.pattern_rewriter import PatternRewriter, RewritePattern

# Iteration builtins whose call shape is exactly
# CallBuiltin(name, args=[func_ref, read_only_record, iter_vals_record, source])
# and whose generated loop function has signature (ro, iter_vals, elem) ->
# iter_vals -- see hipy/cppbackend/__init__.py's codegen for each of these.
# range.iter/while.iter are deliberately excluded: they have a different
# argument shape (range.iter carries start/stop/step as extra trailing
# args; while.iter has no source/element at all), so "source" isn't a
# single list-like value the same way for them.
_ITER_FAMILY = {"list.iter", "dict.iter_keys", "dict.iter_items", "scalar.string.iter"}

_fused_cntr = 0


def _record_type_without(rt: ir.RecordType, member: str) -> ir.RecordType:
    return ir.RecordType([(m, t) for m, t in rt.members if m != member])


class FuseListProducerConsumer(RewritePattern):
    def rewrite(self, op: ir.Operation, rewriter: PatternRewriter):
        match op:
            case ir.CallBuiltin(name=c_name, args=[c_func_ref, c_ro, c_iv, c_source]) if c_name in _ITER_FAMILY:
                pass
            case _:
                return False

        # The consumer's source must be a freshly-created list with no
        # uses other than (1) being packed into some producer loop's
        # read-only-input record and (2) being this consumer's source --
        # i.e. it is never read back, indexed, or handed anywhere else.
        if not isinstance(c_source.producer, ir.CallBuiltin) or c_source.producer.name != "list.create":
            return False
        c_source_uses = rewriter.uses.get(c_source, set())
        if len(c_source_uses) != 2 or op not in c_source_uses:
            return False

        ro_record = None
        for use in c_source_uses:
            if isinstance(use, ir.MakeRecord):
                ro_record = use
        if ro_record is None:
            return False
        val_key = None
        for m, v in ro_record.values.items():
            if v == c_source:
                val_key = m
        if val_key is None:
            return False

        # ro_record must itself be used by exactly one thing: the
        # producer's own list.iter-family call, as that call's
        # read-only-input argument.
        ro_record_uses = rewriter.uses.get(ro_record.result, set())
        if len(ro_record_uses) != 1:
            return False
        p_op = next(iter(ro_record_uses))
        match p_op:
            case ir.CallBuiltin(name=p_name, args=[p_func_ref, p_ro, p_iv, p_source]) if p_name in _ITER_FAMILY:
                if p_ro != ro_record.result:
                    return False
            case _:
                return False

        match p_func_ref.producer:
            case ir.FunctionRef(func=p_func, closure=None):
                pass
            case _:
                return False
        match c_func_ref.producer:
            case ir.FunctionRef(func=c_func, closure=None):
                pass
            case _:
                return False

        # The producer loop must be a pure "accumulator" loop: no
        # loop-carried state of its own (iter_vals is the empty record),
        # so the only thing it does across iterations is mutate the
        # accumulator captured via the read-only-input record.
        if len(p_func.args[1].type.members) != 0:
            return False
        if len(rewriter.uses.get(p_func.args[1], set())) != 0:
            return False

        p_ops = p_func.body.ops
        if len(p_ops) < 3:
            return False
        return_op, makerecord_op, tail_op = p_ops[-1], p_ops[-2], p_ops[-3]
        if not isinstance(return_op, ir.Return):
            return False
        if not (isinstance(makerecord_op, ir.MakeRecord) and len(makerecord_op.values) == 0):
            return False
        if return_op.values != [makerecord_op.result]:
            return False

        # The accumulator mutation is either unconditional -- a plain
        # comprehension/for loop, `result.append(x)`, compiling straight
        # to a top-level list.append -- or wrapped in an IfElse with no
        # `else` clause -- a *filtered* comprehension/genexp,
        # `if cond: result.append(x)`, which the compiler still lowers to
        # an IfElse (both branches just `yield` with no values; the
        # append lives in whichever branch corresponds to the `if` body).
        # if_op is set only for the filtered case: the fused function
        # then has to reproduce the same condition, since only elements
        # that pass the filter may reach the consumer's body at all.
        if_op = None
        skip_branch = None
        append_branch_prefix_ops = ()
        match tail_op:
            case ir.CallBuiltin(name="list.append", args=[acc_val, _elem]):
                append_op = tail_op
            case ir.IfElse(results=[]) as maybe_if:
                append_op = None
                for branch, other in ((maybe_if.ifBody, maybe_if.elseBody), (maybe_if.elseBody, maybe_if.ifBody)):
                    b_ops, o_ops = branch.ops, other.ops
                    if (len(b_ops) >= 2 and isinstance(b_ops[-1], ir.Yield) and b_ops[-1].values == []
                            and isinstance(b_ops[-2], ir.CallBuiltin) and b_ops[-2].name == "list.append"
                            and len(o_ops) == 1 and isinstance(o_ops[0], ir.Yield) and o_ops[0].values == []):
                        append_op = b_ops[-2]
                        acc_val = append_op.args[0]
                        if_op = maybe_if
                        skip_branch = other
                        append_branch_prefix_ops = b_ops[:-2]
                        break
                if append_op is None:
                    return False
            case _:
                return False

        match acc_val.producer:
            case ir.RecordGet(record=acc_record, member=acc_member) if acc_record == p_func.args[
                0] and acc_member == val_key:
                acc_get_op = acc_val.producer
            case _:
                return False
        # Note: ir.IfElse.get_used_values() flattens the used values of
        # both of its nested branches into its own list (so a single
        # top-level scan can tell whether a value is used anywhere inside
        # an if/else without having to recurse) -- which means the
        # PatternRewriter's global `uses` map, built once via that
        # method, records the *containing* IfElse itself as a "use" of
        # acc_val whenever the append lives inside one, in addition to
        # the append CallBuiltin that is the real (only) use. That's not
        # a second independent read of the accumulator -- it's the same
        # one, just also attributed to its enclosing block for that
        # other purpose -- so it must be allowed here too, or every
        # filtered comprehension/genexp would (silently and safely, but
        # incorrectly) fail this check and never fuse.
        allowed_acc_uses = {append_op} if if_op is None else {append_op, if_op}
        if rewriter.uses.get(acc_val, set()) != allowed_acc_uses:
            return False

        # Defensive: the accumulator field must be read exactly once (by
        # acc_get_op above), anywhere in the loop body including inside
        # the IfElse branches for the filtered case. If the loop body
        # reads `result` a second time through some other record_get
        # (e.g. a stray reference to it beyond the single `.append()`
        # call a plain comprehension/for loop produces), the combined
        # read-only record built below -- which deliberately drops the
        # accumulator's field, since the accumulator itself no longer
        # exists after fusion -- would leave that second record_get
        # dangling. Bail out rather than emit unsound IR for a body
        # shape we haven't verified.
        def _iter_all_ops(ops_list):
            for o in ops_list:
                yield o
                for nested_block in o.get_nested_blocks():
                    yield from _iter_all_ops(nested_block.ops)

        for other_op in _iter_all_ops(p_ops):
            if other_op is acc_get_op:
                continue
            match other_op:
                case ir.RecordGet(record=r, member=m) if r == p_func.args[0] and m == val_key:
                    return False

        # --- All checks passed: build the fused function. -------------
        global _fused_cntr
        _fused_cntr += 1

        p_ro_type_without_acc = _record_type_without(p_func.args[0].type, val_key)
        combined_ro_type = ir.RecordType([("p", p_ro_type_without_acc), ("c", c_func.args[0].type)])

        fused_func = ir.Function(rewriter.module, f"fused_list_{_fused_cntr}",
                                 [combined_ro_type, c_func.args[1].type, p_func.args[2].type],
                                 c_func.res_type)
        p_ro_reconstructed = ir.RecordGet(fused_func.body, p_ro_type_without_acc, fused_func.args[0], "p").result
        c_ro_reconstructed = ir.RecordGet(fused_func.body, c_func.args[0].type, fused_func.args[0], "c").result

        p_mapping = {p_func.args[0]: p_ro_reconstructed, p_func.args[2]: fused_func.args[2]}

        def _splice_consumer_body(dest_block, mapping, elem_value):
            # Splice in the consumer's whole body verbatim, with its own
            # read-only-inputs/iter-vals/element parameters remapped onto
            # the fused function's equivalents -- iter_vals flows straight
            # through unchanged (fusion doesn't touch how the consumer
            # threads its own accumulator), and the consumer's per-element
            # parameter becomes the value the producer just computed
            # instead of a read out of the (now nonexistent) intermediate
            # list. use_yield selects Yield instead of Return for the
            # filtered case, where this is spliced inside an IfElse branch
            # rather than at the function's top level.
            c_mapping = {c_func.args[0]: c_ro_reconstructed, c_func.args[1]: mapping["fused_iv"],
                         c_func.args[2]: elem_value}
            for c_body_op in c_func.body.ops:
                if isinstance(c_body_op, ir.Return):
                    ctor = ir.Yield if mapping["use_yield"] else ir.Return
                    ctor(dest_block, [c_mapping[v] if v in c_mapping else v for v in c_body_op.values])
                else:
                    c_body_op.clone(dest_block, c_mapping)

        if if_op is None:
            # Unconditional case: splice in the producer's transform --
            # every op in its loop body except the accumulator
            # record_get and the append/pack/return bookkeeping that
            # only existed to maintain the eliminated list -- then the
            # consumer's body directly at the top level.
            elem_value = None
            for p_body_op in p_ops:
                if p_body_op is acc_get_op:
                    continue
                if p_body_op is append_op:
                    elem_value = p_mapping[append_op.args[1]] if append_op.args[1] in p_mapping else append_op.args[
                        1]
                    continue
                if p_body_op is makerecord_op or p_body_op is return_op:
                    continue
                p_body_op.clone(fused_func.body, p_mapping)
            assert elem_value is not None
            _splice_consumer_body(fused_func.body, {"fused_iv": fused_func.args[1], "use_yield": False}, elem_value)
        else:
            # Filtered case: clone every producer op up to (not
            # including) the trailing IfElse, skipping only the
            # accumulator record_get, then rebuild the IfElse itself:
            # the branch that held the append instead runs the
            # consumer's whole body and produces the consumer's new
            # iter_vals; the other branch just yields the CURRENT
            # iter_vals unchanged, since an element the filter rejects
            # was never handed to the consumer at all.
            for p_body_op in p_ops[:-3]:
                if p_body_op is acc_get_op:
                    continue
                p_body_op.clone(fused_func.body, p_mapping)

            cond_orig = if_op.cond
            cond_mapped = p_mapping[cond_orig] if cond_orig in p_mapping else cond_orig
            new_if = ir.IfElse(fused_func.body, cond_mapped, [c_func.res_type])
            append_is_true_branch = if_op.ifBody is not skip_branch

            def _build_append_branch(dest_block):
                for prefix_op in append_branch_prefix_ops:
                    prefix_op.clone(dest_block, p_mapping)
                elem_value = p_mapping[append_op.args[1]] if append_op.args[1] in p_mapping else append_op.args[1]
                _splice_consumer_body(dest_block, {"fused_iv": fused_func.args[1], "use_yield": True}, elem_value)

            def _build_skip_branch(dest_block):
                ir.Yield(dest_block, [fused_func.args[1]])

            if append_is_true_branch:
                _build_append_branch(new_if.ifBody)
                _build_skip_branch(new_if.elseBody)
            else:
                _build_skip_branch(new_if.ifBody)
                _build_append_branch(new_if.elseBody)

            ir.Return(fused_func.body, [new_if.results[0]])

        # --- Replace the two original calls with one fused call. ------
        p_ro_without_acc_val = rewriter.create(ir.MakeRecord, p_ro_type_without_acc,
                                               {m: v for m, v in ro_record.values.items() if m != val_key}).result
        new_ro_val = rewriter.create(ir.MakeRecord, combined_ro_type,
                                     {"p": p_ro_without_acc_val, "c": c_ro}).result
        new_func_ref = rewriter.create(ir.FunctionRef, fused_func).result

        # The fused call's builtin *name* must be the PRODUCER's family
        # (p_name), not the consumer's (c_name): the name is what tells
        # the C++ backend how to iterate the source and how to extract
        # each raw element (plain value for list.iter, `.first` for
        # dict.iter_keys, `(.first,.second)` for dict.iter_items, a
        # single-char substring for scalar.string.iter) -- properties of
        # `p_source`'s type, not of what the consumer used to do with the
        # (now-eliminated) intermediate list. The accumulation shape
        # (`acc = args[2]; loop { acc = func(ro, acc, elem) }`) is
        # identical across every family, which is what makes reusing the
        # producer's iteration family with the fused function safe here.
        rewriter.replace_with(op, ir.CallBuiltin, name=p_name, args=[new_func_ref, new_ro_val, c_iv, p_source],
                              ret_type=op.ret_type, side_effects=True)
        rewriter.remove(p_op)
        return True


def fuse(module: ir.Module):
    rewriter = PatternRewriter([FuseListProducerConsumer()], module)
    rewriter.rewrite()
    return module