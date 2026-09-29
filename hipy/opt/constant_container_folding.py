# --- Constant folding: set/frozenset literals built from constants -----
#
# hipy/lib/builtins.py's set.__create__ (which frozenset is aliased to)
# never constant-folds: a `set([...])`/`frozenset([...])` call is always
# lowered to a genuinely-traced "build it" sequence -- a set.create
# followed by one set.insert per element (see _fill_from_list) -- even
# when every element is a literal. This is deliberate: it's what lets
# hipy/opt/list_patterns.py's producer/consumer fusion fuse a
# `set(genexp)` with its comprehension source the same way str.join/
# Counter/json.dumps already do. But it means a set/frozenset literal
# written directly in Python source -- e.g. UDFBench's test_stem.py
# `exceptional_early_exit_post_1a = frozenset(['inning', 'outing', ...])`
# -- gets rebuilt (one set.create + N set.insert) every single time
# that code runs, even though escape_analysis can prove the container
# itself never escapes (stack_ptr, not ref_ptr) -- if that code sits
# inside a per-element loop body (as it does for test_stem, called once
# per word), that's a rebuild-from-scratch on every element.
#
# Compare: a `{...}` *dict* literal gets the analogous fast path already
# (hipy/lib/builtins.py's _concrete_dict.__abstract__, matched by
# cppbackend's `ir.Constant(v=v) if isinstance(v, dict)` case) --
# because dict-display syntax hands the tracer a real Python dict object
# directly, trace time recognizes it and short-circuits straight to
# ir.Constant. set/frozenset has no literal-display syntax of its own in
# Python (`{...}` is dict-or-set-comprehension-only, and this UDF style
# always writes `frozenset([...])`), so there's no equivalent trace-time
# fast path -- this pass is the IR-level equivalent, applied after the
# fact instead.
#
# --- What this folds ------------------------------------------------
#
# A `set.create` result R is foldable iff every one of its uses that is
# itself a "set.insert(R, E)" mutation has E a plain ir.Constant (a
# scalar the element type actually is -- str/int/float/bool; nothing
# derived from a runtime value, an isinstance check on E.producer is
# enough since intrinsics.try_narrow/isa already coerce E to the set's
# element type before insertion). Any *other* consumer of R (set.contains,
# set.to_list, being returned, ...) is left exactly where it is, just
# repointed at the new folded ir.Constant(v=frozenset(...)) instead --
# from a data-flow perspective this is the same value, just now computed
# once up front rather than on every call.
#
# Deliberately does NOT try to fold when set.create has no set.insert
# uses at all: that's either a genuinely empty `set()` (nothing to gain)
# or -- more importantly -- the case list_patterns.fuse cares about
# (set(genexp) fused with its comprehension loop, which produces a
# different, non-set.insert-shaped op sequence entirely by the time this
# pass would see it, so there's no conflict either way).
#
# Once folded, cppbackend/__init__.py's existing `ir.Constant(v=v) if
# isinstance(v, (set, frozenset))` case (see generate_op) takes over --
# hoisted to a single process-lifetime C++ global, built once at
# static-init time, exactly like a dict literal already is. The
# now-orphaned set.insert ops, the individual element ir.Constant ops
# (if they had no other use), and -- if the source was a `[...]` list
# literal feeding frozenset(...) -- the list.create/list.append chain
# that built it, are left for hipy/opt/eliminate_dead_code.py to sweep;
# this pass only rewires data flow, it doesn't itself do liveness
# analysis. Runs early in the default pipeline (right after
# canonicalization, before eliminate_dead_code) for exactly that reason.
import hipy.ir as ir
from hipy.opt.pattern_rewriter import PatternRewriter, RewritePattern


class ConstantFoldSetPattern(RewritePattern):
    def rewrite(self, op: ir.Operation, rewriter: PatternRewriter):
        match op:
            case ir.CallBuiltin(name="set.create", result=result):
                uses = rewriter.uses.get(result, set())
                insert_ops = [u for u in uses
                              if isinstance(u, ir.CallBuiltin) and u.name == "set.insert" and u.args[0] is result]
                if not insert_ops:
                    # Empty set(), or a set.create this pass has already
                    # folded past -- either way, nothing to build here.
                    return False

                elems = []
                for iop in insert_ops:
                    elem_val = iop.args[1]
                    if not isinstance(elem_val.producer, ir.Constant):
                        # At least one inserted element isn't a literal
                        # (e.g. set(word_list) -- an honest runtime
                        # container) -- this set.create can't be folded.
                        return False
                    elems.append(elem_val.producer.v)

                # cppbackend/__init__.py's ir.Constant(v=set/frozenset)
                # case always emits a global via builtin::make_ref<...>
                # (a ref_ptr) -- there's no per-call stack storage for a
                # true global to be unboxed *into*, so the folded
                # Constant's type must stay boxed=True regardless of
                # whatever result.type.boxed happened to be on the
                # set.create it replaces (this pass runs before
                # escape_analysis, so that's boxed=True already at trace
                # time -- SetType's own default -- but built explicitly
                # here rather than trusting call-order to keep it that
                # way, since generate_result would otherwise declare a
                # builtin::stack_ptr variable and try to assign a
                # ref_ptr-returning make_ref<...>() into it, a type
                # mismatch the C++ compiler would reject).
                new_const = rewriter.create(ir.Constant, frozenset(elems), ir.SetType(result.type.element_type, boxed=True))
                new_result = new_const.get_produced_values()[0]

                non_insert_uses = uses - set(insert_ops)
                for use in list(non_insert_uses):
                    use.replace_uses(result, new_result)
                    rewriter.uses.setdefault(new_result, set()).add(use)

                for iop in insert_ops:
                    rewriter.remove(iop)
                rewriter.remove(op)
                return True
        return False


def fold(module: ir.Module):
    rewriter = PatternRewriter([ConstantFoldSetPattern()], module)
    rewriter.rewrite()
    return module
