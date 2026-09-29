import hipy.ir as ir
import hipy.opt.eliminate_dead_ifelse_results as eliminate_dead_ifelse_results


def _build_two_result_ifelse():
    """func f(cond: bool) -> i64 {
         a, dead = if cond {
             a1 = const 1; d1 = const 100; yield a1, d1
         } else {
             a2 = const 2; d2 = const 200; yield a2, d2
         }
         return a          # `dead` (position 1) is never read
       }
    Returns (module, fn, ifelse)."""
    module = ir.Module()
    fn = ir.Function(module, "f", [ir.bool], ir.i64)
    ifelse = ir.IfElse(fn.body, fn.args[0], [ir.i64, ir.i64])

    a1 = ir.Constant(ifelse.ifBody, 1, ir.i64).result
    d1 = ir.Constant(ifelse.ifBody, 100, ir.i64).result
    ir.Yield(ifelse.ifBody, [a1, d1])

    a2 = ir.Constant(ifelse.elseBody, 2, ir.i64).result
    d2 = ir.Constant(ifelse.elseBody, 200, ir.i64).result
    ir.Yield(ifelse.elseBody, [a2, d2])

    ir.Return(fn.body, [ifelse.results[0]])
    return module, fn, ifelse


def test_prune_dead_result_position():
    module, fn, ifelse = _build_two_result_ifelse()
    assert len(ifelse.results) == 2

    changed = eliminate_dead_ifelse_results._prune_dead_results(module)

    assert changed
    assert len(ifelse.results) == 1
    assert len(ifelse.return_types) == 1
    if_yield = ifelse.ifBody.ops[-1]
    else_yield = ifelse.elseBody.ops[-1]
    assert len(if_yield.values) == 1
    assert len(else_yield.values) == 1
    # The surviving position is the one still returned.
    assert ifelse.results[0] in fn.body.ops[-1].get_used_values()


def test_prune_leaves_live_results_alone():
    module = ir.Module()
    fn = ir.Function(module, "f", [ir.bool], ir.i64)
    ifelse = ir.IfElse(fn.body, fn.args[0], [ir.i64, ir.i64])
    a1 = ir.Constant(ifelse.ifBody, 1, ir.i64).result
    d1 = ir.Constant(ifelse.ifBody, 100, ir.i64).result
    ir.Yield(ifelse.ifBody, [a1, d1])
    a2 = ir.Constant(ifelse.elseBody, 2, ir.i64).result
    d2 = ir.Constant(ifelse.elseBody, 200, ir.i64).result
    ir.Yield(ifelse.elseBody, [a2, d2])
    # Both positions read this time (e.g. returned as a tuple-like pair
    # via two separate Returns would be invalid IR, so just reference
    # both from a further op's used-values by feeding them into an outer
    # Yield-less consumer: simplest is two Returns is illegal, so use a
    # second IfElse's cond-independent branch is overkill -- a Return can
    # only take one value list, so exercise "both used" via a nested
    # ir.Yield instead, matching how merges actually stay alive when both
    # positions feed something else.
    outer = ir.IfElse(fn.body, fn.args[0], [ir.i64, ir.i64])
    ir.Yield(outer.ifBody, [ifelse.results[0], ifelse.results[1]])
    ir.Yield(outer.elseBody, [ifelse.results[0], ifelse.results[1]])
    ir.Return(fn.body, [outer.results[0]])

    changed = eliminate_dead_ifelse_results._prune_dead_results(module)

    # outer's second position is dead (never read), but the inner
    # ifelse's *own* two positions are both used (by outer's Yields) at
    # the time of this single sweep, so only outer should be pruned.
    assert changed
    assert len(ifelse.results) == 2
    assert len(outer.results) == 1


def test_run_reaches_fixed_point_across_nesting():
    """An inner IfElse's result position can only be seen as dead *after*
    an outer IfElse's own dead position (which is the sole thing
    forwarding it) has been pruned -- a single sweep's uses index is a
    snapshot, so it can't see that cascade in one pass. This is exactly
    the shape a deeply nested if/elif/.../else chain produces: each
    level's merge slot is only unused because the level above it is.
    run()'s interleaved loop must reach fixed point across it."""
    module = ir.Module()
    fn = ir.Function(module, "f", [ir.bool], ir.i64)
    inner = ir.IfElse(fn.body, fn.args[0], [ir.i64, ir.i64])
    a1 = ir.Constant(inner.ifBody, 1, ir.i64).result
    d1 = ir.Constant(inner.ifBody, 100, ir.i64).result
    ir.Yield(inner.ifBody, [a1, d1])
    a2 = ir.Constant(inner.elseBody, 2, ir.i64).result
    d2 = ir.Constant(inner.elseBody, 200, ir.i64).result
    ir.Yield(inner.elseBody, [a2, d2])

    # outer forwards *both* of inner's results, but only its own position
    # 0 is ever read (by Return) -- so at the start of round 1,
    # inner.results[1] looks used (via outer's Yields), and only becomes
    # unused once outer's position 1 is itself pruned.
    outer = ir.IfElse(fn.body, fn.args[0], [ir.i64, ir.i64])
    ir.Yield(outer.ifBody, [inner.results[0], inner.results[1]])
    ir.Yield(outer.elseBody, [inner.results[0], inner.results[1]])
    ir.Return(fn.body, [outer.results[0]])

    # A single sweep only gets outer's dead position; inner's is still
    # hidden behind it.
    eliminate_dead_ifelse_results._prune_dead_results(module)
    assert len(outer.results) == 1
    assert len(inner.results) == 2

    # run()'s fixed-point loop finishes the cascade.
    eliminate_dead_ifelse_results.run(module)
    assert len(inner.results) == 1
