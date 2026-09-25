# ---------------------------------------------------------------------
# Default optimization pipeline.
#
# Every pass below was already implemented and had at least one
# standalone unit test in test/opt/ (canonicalization.py has none of
# its own, but it's a trivial, obviously-safe local peephole), but none
# of them were ever actually invoked from the real compile() path --
# hipy.compiler.compile() traced straight to unoptimized IR and handed
# it to the C++ backend as-is. This wires them in.
#
# Order matters:
#   1. canonicalize          -- fold RecordGet(MakeRecord(...)) locally.
#      Cheap, and unblocks later passes that match on an op's producer
#      chain (a RecordGet standing in the way of seeing a MakeRecord's
#      real source values would hide opportunities from everything
#      after it).
#   2. list_patterns.fuse     -- producer/consumer fusion for list/dict/
#      set-building loops (comprehensions, genexps) whose result feeds
#      straight into exactly one of json.dumps/str.join/set(...)/
#      Counter(...), eliminating the intermediate container entirely.
#      Runs before array fusion for no deep reason -- they don't
#      interact -- but before dead-code elimination, since it's the
#      pass that actually produces the dead list.create/list.append
#      ops eliminate_dead_code then sweeps up.
#   3. array_patterns.canonicalize_array_ops + fuse_array_ops -- turns
#      array.apply_scalar/array.binary_op into array.compute, then
#      fuses chains of array.compute into one combined kernel.
#   4. inline                -- inline ir.Call sites (recursion-guarded,
#      see hipy/opt/inline.py). Deliberately after the fusion passes
#      above so they still see the original, smaller per-helper
#      functions (matching on a helper's own body is how they find
#      what to fuse); inlining first would just make their job harder
#      for no benefit.
#   5. eliminate_dead_code    -- now that canonicalization/fusion/inline
#      have folded away indirections and dropped some ops' last uses,
#      sweep whatever's now unreachable.
#   6. eliminate_dead_symbols -- drop whole helper functions nothing
#      calls any more (inline.py leaves the now-unreferenced original
#      behind; fusion can do the same for a superseded loop-body
#      function).
#   7. eager_free is NOT enabled here. It has a real correctness bug:
#      its "last use" tracking only walks a function's top-level op
#      list, so for a value threaded through a loop (list-iter/range-
#      iter/while-iter's read-only-input/iter-vals record packing --
#      see Context._for/_while) it can identify the wrong point as the
#      last use and free the value while a later loop iteration still
#      needs it. Confirmed by ablation: test/examples/test_fannkuch.py
#      and test_schulze.py -- both call a helper function containing
#      loops from inside another loop -- compile cleanly but return
#      silently wrong output with eager_free enabled, and pass with it
#      disabled; every other test in the suite passes either way. Since
#      a wrong free is memory corruption, not a slowdown, this stays
#      off until its last-use analysis is made loop-aware (it needs to
#      account for the fact that a value captured into a loop's
#      read-only-input/iter-vals record can be read again on every
#      later iteration, not just used once at the packing site).
# ---------------------------------------------------------------------
import hipy.opt.canonicalization as canonicalization
import hipy.opt.list_patterns as list_patterns
import hipy.opt.array_patterns as array_patterns
import hipy.opt.inline as inline
import hipy.opt.eliminate_dead_code as eliminate_dead_code
import hipy.opt.eliminate_dead_symbols as eliminate_dead_symbols
# eager_free is imported by anyone who wants to experiment with it, but
# deliberately not by run_default_optimizations -- see the note above.
import hipy.opt.eager_free as eager_free
import hipy.opt.escape_analysis as escape_analysis
from hipy import ir


def run_default_optimizations(module: "ir.Module", entry_fn_name: str):
    canonicalization.canonicalize(module)
    list_patterns.fuse(module)
    array_patterns.canonicalize_array_ops(module)
    array_patterns.fuse_array_ops(module)
    inline.run(module)
    eliminate_dead_code.run(module)
    eliminate_dead_symbols.run(module, entry_fn_name)
    # Last, deliberately: a full fresh scan of the final module rather
    # than an incremental worklist pass, so unlike list_patterns.fuse it
    # can't miss anything inside code another pass cloned -- but for the
    # same reason it has to run after everything that still adds, removes
    # or clones ops. It only flips a type annotation (list/dict/set
    # `boxed`, see ir.py) from true to false for values proven never to
    # escape their function; see escape_analysis.py for the soundness
    # condition and cppbackend/__init__.py + builtin_commons.h's
    # fast_stack_ptr for what that changes in the generated C++.
    escape_analysis.apply_unboxing(module)
    return module
