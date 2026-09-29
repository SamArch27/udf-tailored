# --- Optimization pass: per-result-position dead code elimination for
# ir.IfElse. --------------------------------------------------------------
#
# eliminate_dead_code.py treats every multi-result op at whole-op
# granularity: an op is kept alive iff *any* of its produced values is
# used, and (separately, unconditionally) any operand of an ir.Return or
# ir.Yield is treated as used regardless of whether the value it feeds
# ultimately escapes anywhere. ir.IfElse is the one op in this IR with
# nested blocks and can produce *several* results at once (one per Yield
# position in its ifBody/elseBody), so those two rules combine badly for
# it: ir.IfElse.has_side_effects() is unconditionally True whenever either
# branch's terminating Yield is present (Yield.has_side_effects() is
# always True), which is always -- so an IfElse is never itself pruned as
# a whole op, and *every* operand of both branches' Yields is
# unconditionally marked live by the "if op.has_side_effects():
# used_values.update(op.get_used_values())" branch of
# eliminate_dead_code_, with no per-position check of whether the
# corresponding merge result (op.results[i]) is ever actually read again
# after the IfElse. A value forwarded into a never-read merge slot --
# e.g. one arm of an if/elif/.../else chain re-computing or re-aliasing a
# value that only some other arm's result position actually needs --
# stays alive (and, if it is a container-typed global, stays boxed:
# escape_analysis._is_safe conservatively treats "used by nothing" the
# same as "used unsafely", since it only ever proves values *safe*, never
# specifically prunes ones with zero downstream reads) purely because
# eliminate_dead_code_ never asks "is *this result position* read", only
# "is *some* result position of this op read, and is this operand fed to
# a Yield at all".
#
# This pass closes that specific gap, without touching
# eliminate_dead_code.py's whole-op logic (which is correct for every op
# with a single result, i.e. everything except ir.IfElse):
#
#   For every ir.IfElse in the module, for every result position i: if
#   op.results[i] has zero uses anywhere in the module (per a fresh
#   whole-module uses index, same shape as escape_analysis._ModuleIndex),
#   drop that position from op.results and op.return_types, and drop the
#   matching operand (same index i) from *both* branches' terminating
#   ir.Yield.values. Both branches are pruned together, unconditionally,
#   at the same index -- op.results[i] is a single merged value with one
#   Yield-position contributor per branch, so if nothing downstream reads
#   it, neither branch's contributor is needed either, regardless of
#   whether the two branches compute that contributor the same way.
#
# This alone does not remove anything else -- the value that used to be
# each branch's now-dropped Yield operand is simply no longer referenced
# by that Yield, and may or may not have other uses within its own
# branch. Whether *it* is now dead is exactly the question
# eliminate_dead_code.py's ordinary per-block sweep already answers
# correctly (nested blocks are processed before the block containing
# them, and IfElse.get_used_values() re-flattens the branches' *current*
# op lists every time it's called, so once a Yield's operand list has
# shrunk, that dropped value no longer shows up as "used via the parent
# IfElse" either) -- so run() interleaves this pass with an ordinary
# eliminate_dead_code.run() to let that cascade all the way through.
#
# Cascading across *nesting* needs more than one round: pruning an outer
# IfElse's dead position drops a Yield operand that might itself be an
# inner IfElse's result, which can only be seen to have zero uses *after*
# that outer Yield operand is actually gone (the uses index used to
# decide "is this result dead" is a snapshot taken at the start of one
# sweep, so a use that this same sweep is about to delete elsewhere still
# counts within it). run() therefore loops pruning-then-DCE to a fixed
# point (bounded defensively, since nothing in this pass's own logic
# should ever produce a chain longer than the IR's nesting depth, and
# arbitrarily deep if/elif/.../else chains are exactly the shape that
# motivated this pass in the first place -- see the Porter2-stemmer-style
# test cases this was built against).
#
# Purely a structural edit to already-dead-per-position IR (removed
# results/return_types/Yield operands) -- no new ops, no type changes.
# Place in the pipeline: after canonicalization/fusion/inlining have
# settled the IR's shape (same reasoning as eliminate_dead_code itself),
# and *before* escape_analysis/view_analysis, since a global that only
# looks "used" through a dead merge slot (this pass's whole reason to
# exist) can block escape_analysis._is_safe from proving it unboxable --
# pruning the dead slot first gives that pass a real shot at it.
import hipy.ir as ir
from hipy.opt.escape_analysis import _all_ops, _ModuleIndex


def _prune_dead_results(module: ir.Module) -> bool:
    """One sweep over the whole module: drops every ir.IfElse result
    position with zero uses (per a freshly-built whole-module uses
    index), together with the matching operand of both branches'
    terminating ir.Yield. Returns True iff anything was pruned, so run()
    knows whether another round (uses index rebuilt, DCE re-run) could
    still find more. Read the module docstring above for why one sweep
    is not always enough on its own."""
    idx = _ModuleIndex.build(module)
    changed = False
    for fn in module.block.ops:
        for op in _all_ops(fn.body):
            if not isinstance(op, ir.IfElse) or not op.results:
                continue
            dead = {i for i, r in enumerate(op.results) if not idx.uses_by_value.get(r)}
            if not dead:
                continue
            if_yield = op.ifBody.ops[-1]
            else_yield = op.elseBody.ops[-1]
            # Every IfElse's branches are required (by construction, see
            # ir.py's IfElse/Yield) to end in exactly the Yield that
            # supplies op.results -- one operand per result, same order,
            # in both branches.
            assert isinstance(if_yield, ir.Yield) and len(if_yield.values) == len(op.results)
            assert isinstance(else_yield, ir.Yield) and len(else_yield.values) == len(op.results)
            keep = [i for i in range(len(op.results)) if i not in dead]
            op.results = [op.results[i] for i in keep]
            op.return_types = [op.return_types[i] for i in keep]
            if_yield.values = [if_yield.values[i] for i in keep]
            else_yield.values = [else_yield.values[i] for i in keep]
            changed = True
    return changed


def run(module: ir.Module, max_iterations: int = 64) -> ir.Module:
    """Prunes dead ir.IfElse result positions and re-runs ordinary
    dead-code elimination, alternating to a fixed point (bounded
    defensively -- see the module docstring's note on why nesting can
    need more than one round, and why that's still expected to terminate
    well inside this bound for any IR this compiler actually produces)."""
    import hipy.opt.eliminate_dead_code as eliminate_dead_code
    for _ in range(max_iterations):
        if not _prune_dead_results(module):
            break
        eliminate_dead_code.run(module)
    return module
