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
#   5b. eliminate_dead_ifelse_results -- eliminate_dead_code above only
#      prunes whole ops; it has no notion of one result position of a
#      multi-result op (only ir.IfElse has more than one) being read
#      while another isn't, so a value forwarded into a never-read merge
#      slot survives it untouched. This closes that gap, interleaved
#      with another round of ordinary eliminate_dead_code so whatever a
#      pruned merge slot's branch-local contributor no longer needs gets
#      swept too -- see its own module docstring for the full soundness
#      argument and why nested if/elif/.../else chains need more than
#      one round. Placed right after eliminate_dead_code and before
#      escape_analysis/view_analysis below: a global that only *looks*
#      used through a dead merge slot can otherwise block
#      escape_analysis._is_safe from ever proving it unboxable.
#   6. eliminate_dead_symbols -- drop whole helper functions nothing
#      calls any more (inline.py leaves the now-unreferenced original
#      behind; fusion can do the same for a superseded loop-body
#      function).
#   6b. peepholes + stream_producers -- local rewrites now that inlined
#      helpers meet their callers: s.split(sep)[k]/findall(...)[k] find
#      only the k-th piece, len(a & b)/len(a | b) count without building
#      the set, Counter-style `d[k] = d.get(k) + 1` is one try_emplace,
#      s[i] == "c" compares a char, acc + json.dumps(x) escapes onto acc;
#      a for-loop over split/findall/nlargest walks the pieces as they
#      are found instead of building the list. Then dead code again.
#      (Their loop bodies take the piece as a std::string_view where they
#      only read it: stream_producers.apply_views, after view_analysis.)
#   6c. escape_analysis, view_analysis, record_by_ref -- type annotations
#      only, on the final shape of the module (see each pass below).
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
import hipy.opt.constant_container_folding as constant_container_folding
import hipy.opt.list_patterns as list_patterns
import hipy.opt.array_patterns as array_patterns
import hipy.opt.inline as inline
import hipy.opt.eliminate_dead_code as eliminate_dead_code
import hipy.opt.eliminate_dead_ifelse_results as eliminate_dead_ifelse_results
import hipy.opt.eliminate_dead_symbols as eliminate_dead_symbols
# eager_free is imported by anyone who wants to experiment with it, but
# deliberately not by run_default_optimizations -- see the note above.
import hipy.opt.eager_free as eager_free
import hipy.opt.escape_analysis as escape_analysis
import hipy.opt.view_analysis as view_analysis
import hipy.opt.record_by_ref as record_by_ref
import hipy.opt.stream_producers as stream_producers
import hipy.opt.list_views as list_views
import hipy.opt.suffix_tries as suffix_tries
import hipy.opt.peepholes as peepholes
import hipy.opt.structure_specialization as structure_specialization
from hipy import ir

# Optimizations that can be switched off, for ablations (the DuckDB extension registers one
# variant of a UDF per switched-off pass, see benchmarking/UDFBench/extension). The names are the
# figure's passes:
#   "pipelining"   -- list_patterns.fuse, peepholes, stream_producers.apply (producer/consumer
#                     fusion: no intermediate list, string or record between two operations)
#   "unboxing"     -- escape_analysis.apply_unboxing (containers that never escape live on the stack)
#   "copy_elision" -- view_analysis, stream_producers.apply_views, record_by_ref (views and
#                     references instead of copies)
#   "structure"    -- structure_specialization (perfect hash tables for read-only constants) and
#                     suffix_tries (endswith against constant suffix lists as one reversed trie)
#   "regex"        -- regex compilation: re.* ops get a matcher generated for their pattern
#                     (hipy/regex_scanner.py) for ASCII subjects, PCRE2 for the rest
#   "batching"     -- stream_producers.batch_filter_joins: a filtered join whose filter is a lookup in
#                     a constant set makes its lookups 8 at a time (builtin::string::filter_join_lookup)
#   "bloom"        -- structure_specialization: a Bloom filter in front of a large set (MIN_BLOOM keys)
PASSES = ("pipelining", "unboxing", "copy_elision", "structure", "regex", "batching", "bloom")
# Finer switches within "structure", for the paper's progressive measurement only (no ablation
# variant of their own): "perfect_hash" off -- the tables (and a hot tier) are ordinary hash sets
# (builtin::phf::HashSetTable over string_set) instead of perfect hashes; "tries" off -- no suffix
# tries. (benchmarking/UDFBench/extension/build_extension.py --variant-set progressive)
SUB_PASSES = ("perfect_hash", "tries")
DISABLED = set()


def run_default_optimizations(module: "ir.Module", entry_fn_name: str):
    on = lambda name: name not in DISABLED
    canonicalization.canonicalize(module)
    # Right after canonicalize, before anything else touches container
    # ops: folds a set.create + all-constant set.insert chain (the shape
    # set(...)/frozenset(...) always lowers to -- see
    # constant_container_folding.py's module docstring) into a single
    # ir.Constant(v=frozenset(...)), so it gets the same one-time
    # process-lifetime global hoisting a dict literal already gets
    # (generate_op's `ir.Constant(v=v) if isinstance(v, (set, frozenset))`
    # case) instead of being rebuilt from scratch on every call --
    # catastrophic when that set/frozenset literal sits inside a
    # per-element loop body. Deliberately does not touch a set(genexp)
    # (non-constant insert args), so it can't steal anything
    # list_patterns.fuse below would otherwise fuse.
    constant_container_folding.fold(module)
    if on("pipelining"):
        list_patterns.fuse(module)
    array_patterns.canonicalize_array_ops(module)
    array_patterns.fuse_array_ops(module)
    inline.run(module)
    eliminate_dead_code.run(module)
    eliminate_dead_ifelse_results.run(module)
    eliminate_dead_symbols.run(module, entry_fn_name)
    # After inlining (a split inside an inlined helper meets the loop that walks it only now) and
    # before the analyses below, which see the rewritten loops: a for-loop over s.split(...)/
    # findall(...) walks the pieces as they are found, without building the list.
    if on("pipelining"):
        peepholes.apply(module)
        stream_producers.apply(module)
        stream_producers.hoist_json_escapes(module)     # (combinations' pairs: each name escaped once)
        stream_producers.fuse_filter_joins(module)      # (sep.join(x for x in s.split() if p(x)): one loop)
        if on("batching"):
            stream_producers.batch_filter_joins(module) # (... if k not in STOP: lookups batched, SIMD)
    eliminate_dead_code.run(module)     # (constants only the rewritten ops used)
    # (and helper functions they no longer call: e.g. a filter's predicate, once batch_filter_joins
    # made its lookups itself -- else its constant tables would still be built and emitted)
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
    if on("unboxing"):
        escape_analysis.apply_unboxing(module)
    # Also last, and specifically after unboxing: an independent type
    # annotation (StringType.view, see ir.py) marking scalar.string.substr
    # results provably safe as a non-owning std::string_view instead of an
    # owned std::string copy, plus a pin (SSAValue.pinned_by_view) on each
    # view's source string so cppbackend's move-on-last-use optimization
    # can never move it out from under a still-live view. See
    # view_analysis.py's module docstring for the soundness condition.
    if on("copy_elision"):
        view_analysis.apply_view_specialization(module)
    # ... and a streaming loop's body takes its piece as a std::string_view when it only reads it,
    # and a split whose pieces are only read gives a list of views (list_views.py).
    if on("copy_elision"):
        stream_producers.apply_views(module)
        list_views.apply(module, entry_fn_name)
    # Last of all: only retypes records (and the parameters receiving them) and pins values, so
    # it sees the final shape of every loop and try/except. See record_by_ref.py.
    if on("copy_elision"):
        record_by_ref.apply(module)
    # Last of all: read-only constant dicts/sets with string keys become perfect hash tables
    # built here, at compile time (see structure_specialization.py). It changes the C++ type of
    # the constant and of every record field that carries it, so nothing may run after it that
    # matches on types structurally.
    if on("structure"):
        structure_specialization.apply(module)
    if on("tries"):
        suffix_tries.apply(module)      # (constant suffix lists: one reversed trie, see suffix_tries.py)
    if on("regex"):
        for fn in module.block.ops:
            if isinstance(fn, ir.Function):
                for op in escape_analysis._all_ops(fn.body):
                    if isinstance(op, ir.CallBuiltin) and op.name.startswith("re.") and (op.attributes or {}).get("pattern"):
                        op.attributes = dict(op.attributes, scan=True)
    return module
