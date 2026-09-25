# ---------------------------------------------------------------------
# Speculative type specialization for dynamically-typed builtins.
#
# hipy/lib/json.py's `loads()` (and its loads_dict_str_str/
# loads_list_list_str/loads_list_dict_str_str siblings) each give a
# single, hardcoded, concrete static return type to what is genuinely a
# dynamically-typed function in real Python -- real json.loads can
# return str/int/float/bool/None/list/dict depending on content, but
# HiPy has no variant/union type to give that a single static C++ type.
# Before this module, a UDF author who wanted more than one shape had to
# hand-write a separate top-level copy of the whole UDF per shape, each
# calling a different, explicitly-named loads_* variant (see
# test/udfbench/test_jsonparse.py's jsonparse_dict_variant/
# jsonparse_list_variant for the hand-written precedent this
# automates).
#
# This module does that automatically: given one UDF written with plain,
# generic `json.loads(...)` calls, and an ordered list of candidate
# shapes (for now supplied directly by the caller/test harness --
# eventually intended to come from an LLM reading the UDF's source and
# comments, see the module docstring discussion this followed from), it:
#
#   1. Builds one full copy of the UDF's source per candidate shape, with
#      every `json.loads(...)` call site rewritten to call that shape's
#      concretely-typed builtin (json.loads_dict_str_str, etc.) --
#      textual/AST rewriting, not a runtime flag, so each copy is a
#      genuinely separate, ordinarily-compilable HiPy function with no
#      shared mutable state between candidates.
#   2. Compiles each copy on its own, strictly (fallback=False) --  a
#      copy whose body doesn't type-check under its assumed shape (e.g.
#      json.dumps only accepts list[str], so a dict[str,str]-shaped copy
#      of jsort fails to compile) is silently dropped, per the design
#      goal that not every candidate has to compile for this to be
#      useful; if only one candidate survives (or even zero), that's a
#      valid outcome.
#   3. Generates one dispatcher function, with the UDF's own signature,
#      whose body is nested try/except calling each surviving candidate
#      in priority order and falling through, last, to a call that
#      bridges the *entire original, untouched* pyfunc to real CPython
#      (see _force_python_call below) -- not a HiPy-recompiled variant.
#      This reuses HiPy's existing try/except lowering (context.py's
#      Context.try_except, generalized here to N-way purely by nesting --
#      no new IR or codegen) and the existing whole-function-to-python
#      bridge (HLCFunctionValue.__topython__, hipy/value.py -- the same
#      mechanism that already lets a compiled function call an arbitrary
#      plain Python function, see test/test_call_py.py) instead of
#      building any new dispatch mechanism. The dispatcher must be
#      compiled with fallback=False for its own try/except structure
#      (each surviving candidate must be a hard, fully-static call -- see
#      the module-level note on why a per-call dynamic bridge doesn't
#      work) while the *default* leaf still needs a genuine bridge; see
#      _force_python_call for how that's done explicitly rather than via
#      the automatic NotImplementedError-triggered path.
#
# Why the default branch bridges the *whole* UDF rather than just
# json.loads: an earlier version of this module rewrote json.loads(...)
# to a small helper that raised NotImplementedError, relying on
# perform_call's automatic NotImplementedError -> to_python() fallback to
# bridge just that one call, then let HiPy's own compiler keep tracing
# the rest of the UDF body against the resulting dynamically-typed
# (py::object) value. That doesn't work in general: context.py's for-loop
# compilation (_for) has no notion of iterating a dynamically-typed
# value's elements (it needs a statically known per-element type to
# generate a real C++ loop) -- so any UDF whose body iterates the loaded
# value directly (a plain `for x in json.loads(...)`, or a comprehension,
# which is what most of UDFBench does) would fail to compile its default
# branch with `RuntimeError: Invalid iter_type ...`, even though the
# *call itself* bridged successfully. Bridging the whole function up
# front sidesteps this: isinstance checks, for loops, comprehensions --
# everything the UDF's own unmodified source does -- then run as real,
# unrestricted CPython, with no HiPy compile-time involvement at all.
#
# Runtime behavior: each surviving static candidate's own loads_* builtin
# already throws builtin::HipyError when the actual JSON doesn't match
# its assumed shape (see cppbackend's json_loads_* implementations) --
# that's what the nested try/except dispatches on. The parse itself still
# happens once per *attempted* candidate (not once total across all
# candidates), since each candidate independently calls
# nlohmann::json::parse on the same input string; see the
# parse-once-per-attempt tradeoff noted in compile_speculative's
# docstring.
# ---------------------------------------------------------------------
import ast
import inspect
import linecache
import textwrap

import hipy
import hipy.compiler as compiler
from hipy.function import HLCFunction
from hipy.test_utils import not_constant


def _exec_generated(src, filename, g):
    """execs generated source under `filename` and registers it with
    linecache, so later inspect.getsource(...) calls on the functions it
    defines (which is exactly what stage_and_compile does to every
    function it compiles, including ones built here) succeed. A bare
    compile()+exec() with a synthetic '<...>' filename traces and runs
    fine, but inspect.getsource requires the source to be retrievable
    from a real file or from linecache -- without this, HiPy's own
    staging of these generated functions fails with 'could not get
    source code' the moment they're actually called during tracing."""
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    code = compile(src, filename=filename, mode="exec")
    exec(code, g)

# Candidate-shape name -> the hipy.lib.json attribute name a
# `json.loads(...)` call site should be rewritten to call for that shape.
LOADS_VARIANTS = {
    "list[str]": "loads",
    "dict[str,str]": "loads_dict_str_str",
    "list[list[str]]": "loads_list_list_str",
    "list[dict[str,str]]": "loads_list_dict_str_str",
}

@hipy.raw
def _force_python_call(fn_value, *arg_values, _context):
    """Bridges an entire call to real, dynamically-typed Python, via the
    same HLCFunctionValue.__topython__ mechanism (hipy/value.py) that
    already lets a compiled function call an arbitrary uncompiled Python
    function (see test/test_call_py.py's fn_call_py_fn/foo) -- just
    invoked explicitly here instead of relying on a NotImplementedError
    to trigger it automatically (see the module docstring for why: the
    automatic path only bridges the one failing call, not everything
    downstream of it, and HiPy's for-loop compilation can't handle a
    dynamically-typed iterable). `fn_value` must be a ValueHolder
    wrapping an HLCFunctionValue for a real, plain top-level Python
    function (an HLCFunction, i.e. something @hipy.compiled_function or
    plain HLCFunction(...) would wrap) -- used as the default/last-resort
    leaf of a speculative dispatcher (see compile_speculative), called
    with the *original*, unmodified UDF, so its whole body -- isinstance
    checks, for loops, comprehensions, everything -- runs as genuine
    CPython with no HiPy compile-time restrictions."""
    bridged = _context.to_python(fn_value)
    return _context.perform_call(bridged, list(arg_values))


class _RewriteJsonLoads(ast.NodeTransformer):
    """Rewrites every `json.loads(...)` call in a function body to
    `json.<target_attr>(...)`. Only matches calls whose callee is
    literally the attribute `loads` on a bare name `json` -- exactly the
    shape every UDFBench UDF in this codebase uses (`import json` at
    module scope, `json.loads(...)` in the body); anything more exotic
    (aliased imports, `from json import loads`) isn't handled and is left
    untouched, which just means it won't be recognized as a candidate
    call site, not a correctness problem."""

    def __init__(self, target_attr):
        self.target_attr = target_attr

    def visit_Call(self, node):
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=ast.Name(id="json"), attr="loads"):
                node.func = ast.Attribute(value=node.func.value, attr=self.target_attr,
                                          ctx=ast.Load())
        return node


def _make_variant(pyfunc, target_attr, suffix):
    """Returns a new, plain (undecorated) function: a copy of pyfunc's
    source with every `json.loads(...)` call rewritten to
    `json.<target_attr>(...)` and renamed to `<original>_<suffix>` so it
    doesn't collide with the original or with other variants when they
    share a globals dict / compiled module."""
    src = textwrap.dedent(inspect.getsource(pyfunc))
    tree = ast.parse(src)
    fn_def = tree.body[0]
    assert isinstance(fn_def, (ast.FunctionDef, ast.AsyncFunctionDef))
    fn_def.decorator_list = []
    new_name = f"{fn_def.name}_{suffix}"
    fn_def.name = new_name
    _RewriteJsonLoads(target_attr).visit(fn_def)
    ast.fix_missing_locations(tree)
    g = dict(pyfunc.__globals__)
    _exec_generated(ast.unparse(tree), f"<speculative:{new_name}>", g)
    return g[new_name]


def _make_entry(name, callee_hlc, n_args, globals_base):
    """Generates (as real source text, exec'd with a globals dict that
    binds `callee_hlc`'s own name to the HLCFunction instance itself --
    matching the pattern every hand-written test entry point in this
    codebase uses, e.g. test_jaccard.py's
    `compiled_jaccard_scalar_variant_no_except = hipy.compiled_function(...)`
    followed by a zero-arg @hipy.compiled_function entry that calls it by
    name) a zero-arg HLCFunction that calls `callee_hlc` with n_args
    generic not_constant(...) string arguments. A plain Python closure
    can't be used here instead: HiPy's AST stager works from
    inspect.getsource() and resolves names through the traced function's
    __globals__ dict, so the callee has to be reachable as an actual
    global binding, not a captured local."""
    callee_name = callee_hlc.pyfunc.__name__
    args_src = ", ".join(["not_constant('{}')"] * n_args)
    src = (
        f"def {name}():\n"
        f"    return {callee_name}({args_src})\n"
    )
    g = dict(globals_base)
    g[callee_name] = callee_hlc
    g["not_constant"] = not_constant
    _exec_generated(src, f"<speculative-entry:{name}>", g)
    return HLCFunction(g[name])


def _pretest_compiles(hlc_fn, n_args, globals_base):
    """Checks (strictly, fallback=False) whether hlc_fn -- called with
    n_args generic not_constant(...) string arguments, matching every
    UDFBench UDF's signature (str in, str/float/... out) -- compiles at
    all. Wrapped in its own zero-arg entry function and compiled the same
    way every other test in this codebase compiles a parameterized UDF:
    HiPy resolves a parameterized function's argument types from how it's
    *called*, not from an explicit arg_types list, so the only way to
    trace hlc_fn's body at all is to call it from within some entry
    point. The example arguments' content is irrelevant here -- only
    their static type (str) matters for whether tracing succeeds -- so a
    placeholder string repeated n_args times is enough."""
    entry_hlc = _make_entry(f"__pretest_{hlc_fn.pyfunc.__name__}", hlc_fn, n_args, globals_base)
    try:
        compiler.compile(entry_hlc, fallback=False, debug=False, optimize=False)
        return True
    except Exception:
        return False


def compile_speculative(pyfunc, candidate_types):
    """Builds and returns an HLCFunction for `pyfunc` (a plain, undecorated
    Python function whose body calls generic `json.loads(...)`) that
    dispatches, at runtime, across the given ordered list of candidate
    shape names (keys of LOADS_VARIANTS) -- trying each one that survives
    compilation, in order, and falling back to the always-correct dynamic
    interpreter bridge if none of them fit the actual input.

    Use it exactly like `hipy.compiled_function` would be used on the
    generic version of the UDF: wrap the result's `.pyfunc` isn't needed
    by callers, the returned HLCFunction is called directly, e.g.
        my_udf = compile_speculative(my_udf_generic, ["list[str]", "dict[str,str]"])
        # then, in an entry point:
        print(my_udf(some_str_arg))

    Note on performance (not correctness): each surviving candidate that
    gets *attempted* at runtime does its own independent
    nlohmann::json::parse of the input -- there is currently no shared
    single parse across attempts (that would require a candidate to
    dispatch on an already-parsed tree rather than re-parsing from the
    string, which needs new codegen -- see the design discussion this
    module followed from). For the common case (the first/highest
    priority candidate matches), this costs nothing extra -- only the one
    parse the matching candidate itself needs. It's only inputs that fail
    every candidate and fall through to the dynamic bridge that pay for
    N failed parses plus the real one; that's the deliberately
    deprioritized, off-hot-path case.
    """
    n_args = len(inspect.signature(pyfunc).parameters)
    globals_base = dict(pyfunc.__globals__)

    surviving = []
    for i, shape in enumerate(candidate_types):
        if shape not in LOADS_VARIANTS:
            raise ValueError(f"unknown candidate shape {shape!r}; known shapes: {list(LOADS_VARIANTS)}")
        variant_pyfunc = _make_variant(pyfunc, LOADS_VARIANTS[shape], f"mode{i}")
        hlc = HLCFunction(variant_pyfunc)
        if _pretest_compiles(hlc, n_args, globals_base):
            surviving.append((shape, hlc))

    # The default leaf calls the *original*, untouched pyfunc through
    # _force_python_call -- not a HiPy-recompiled variant (see the
    # module docstring for why: HiPy's for-loop compilation can't handle
    # a dynamically-typed iterable, so a partially-bridged variant that
    # still relies on HiPy to compile its own for-loops/comprehensions
    # fails for exactly the UDFs this is meant to help).
    orig_hlc = HLCFunction(pyfunc)

    arg_names = list(inspect.signature(pyfunc).parameters.keys())
    arg_list = ", ".join(arg_names)

    # Baked into the generated source directly, rather than assigned to
    # dispatch_fn.__name__ after the fact: stage_and_compile looks the
    # compiled function back up from its own globals dict by
    # func.__name__ (`globals[func.__name__]`), and that globals dict
    # (copied from pyfunc.__globals__) still has pyfunc's own original
    # name bound to the un-staged original function -- renaming after
    # exec would make that lookup silently resolve to the wrong (original,
    # generic, non-speculative) function instead of the dispatcher.
    dispatch_name = f"{pyfunc.__name__}__speculative_dispatch"
    lines = [f"def {dispatch_name}({arg_list}):"]
    depth = 1
    for shape, hlc in surviving:
        lines.append("    " * depth + "try:")
        lines.append("    " * (depth + 1) + f"return {hlc.pyfunc.__name__}({arg_list})")
        lines.append("    " * depth + "except:")
        depth += 1
    orig_arg_list = ", ".join([pyfunc.__name__] + arg_names)
    lines.append("    " * depth + f"return _force_python_call({orig_arg_list})")
    dispatcher_src = "\n".join(lines)

    g = dict(globals_base)
    for shape, hlc in surviving:
        g[hlc.pyfunc.__name__] = hlc
    g[pyfunc.__name__] = orig_hlc
    g["_force_python_call"] = _force_python_call
    _exec_generated(dispatcher_src, f"<speculative-dispatch:{pyfunc.__name__}>", g)
    dispatch_fn = g[dispatch_name]

    result = HLCFunction(dispatch_fn)
    result.surviving_candidate_types = [shape for shape, _ in surviving]
    return result
