# ---------------------------------------------------------------------
# Speculative type specialization for dynamically-typed builtins.
#
# Real json.loads can return str/int/float/bool/None/list/dict depending
# on content, but HiPy has no variant/union type to give that a single
# static C++ type. Before this module, a UDF author who wanted more than
# one shape had to hand-write a separate top-level copy of the whole UDF
# per shape, each calling a different, explicitly-named loads_* variant
# (see test/udfbench/test_jsonparse.py's jsonparse_dict_variant/
# jsonparse_list_variant for the hand-written precedent this automates).
#
# This module does that automatically: given one UDF written with plain,
# generic `json.loads(...)` calls, and an ordered list of candidate
# shapes (for now supplied directly by the caller/test harness --
# eventually intended to come from an LLM reading the UDF's source and
# comments, see the module docstring discussion this followed from,
# ranked most-likely-first), it:
#
#   1. Builds one full copy of the UDF's source per candidate shape, with
#      every `json.loads(...)` call site rewritten to a plain attribute
#      read on a shared, already-parsed record (see _RewriteJsonLoads and
#      _make_parse_dispatch_loader) -- textual/AST rewriting, not a
#      runtime flag, so each copy is a genuinely separate, ordinarily-
#      compilable HiPy function with no shared mutable state between
#      candidates. Each shape is written as a small type-annotation-like
#      string --
#      "list[str]", "dict[str,str]", "list[dict[str,list[str]]]", etc.
#      -- parsed by hipy/json_shapes.py's grammar (str, list[...], and
#      dict[str,...], nested arbitrarily), not limited to a fixed,
#      hand-written menu of shapes: a UDF can specialize on whatever
#      shape actually suits it.
#   2. Compiles each copy on its own, strictly (fallback=False) --  a
#      copy whose body doesn't type-check under its assumed shape (e.g.
#      json.dumps only accepts list[str], so a dict[str,str]-shaped copy
#      of jsort fails to compile) is silently dropped, per the design
#      goal that not every candidate has to compile for this to be
#      useful; if only one candidate survives (or even zero), that's a
#      valid outcome.
#   3. Generates one dispatcher function, with the UDF's own signature,
#      that parses each `json.loads(...)` call site's input exactly ONCE
#      via the "json.parse_dispatch" builtin (one simdjson DOM parse
#      per call site -- see hipy/cppbackend/__init__.py's codegen for
#      it), passing it the *entire, priority-ordered* candidate_types
#      list for that call site. Unlike an classify-then-reparse design,
#      this single call both classifies *and* converts: it returns one
#      record (a hipy.internal_values._named_tuple) with an `idx` field
#      (the position, in candidate_types, of the first/highest-priority
#      shape the data matches, or -1) *and* one concretely-typed value
#      field per candidate shape (`v0`, `v1`, ...), all built from that
#      one parse tree. Because `idx` is exactly this UDF's own
#      candidate_types position -- not a fixed global tag -- candidate 0
#      (the caller's ranked-most-likely shape) is always checked first
#      and compared against 0, without any separate shape->tag table to
#      keep in sync: the dispatcher's if/elif chain (compiling to a real
#      C++ if/else-if chain, not exceptions) just compares `idx` against
#      each surviving candidate's own position, in priority order, and
#      calls whichever candidate matches, passing it the *same* record
#      (see _make_variant) -- and, if none match, falls through, last, to
#      a call that bridges the *entire original, untouched* pyfunc to
#      real CPython (see _force_python_call below), not a
#      HiPy-recompiled variant. Each candidate's own `json.loads(...)`
#      call sites are rewritten (see _RewriteJsonLoads) to plain
#      attribute access on the record it's given (`__pd_<name>.v{i}`) --
#      not a call, and no second parse: the C++ this compiles to is a
#      genuine, zero-cost std::get<...> on a std::tuple already built by
#      the one earlier json.parse_dispatch call. Uses the existing
#      whole-function-to-python bridge (HLCFunctionValue.__topython__,
#      hipy/value.py -- the same mechanism that already lets a compiled
#      function call an arbitrary plain Python function, see
#      test/test_call_py.py) for the default leaf. The dispatcher must be
#      compiled with fallback=False (each surviving candidate must be a
#      hard, fully-static call -- see the module-level note on why a
#      per-call dynamic bridge doesn't work) while the *default* leaf
#      still needs a genuine bridge; see _force_python_call for how
#      that's done explicitly rather than via the automatic
#      NotImplementedError-triggered path.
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
# Shared-candidate-list / multiple call sites: when a UDF has more than
# one `json.loads(...)` call site (only jaccard, among UDFBench's own
# UDFs), every call site's classified index must match the *same*
# candidate's position for that candidate's if/elif branch to be taken
# (see compile_speculative's dispatcher generation) -- i.e. all call
# sites are still speculated under one shared assumed shape per
# candidate, exactly as before; a genuinely heterogeneous input (one call
# site's data matches a shape the other's doesn't) falls through to the
# whole-function dynamic bridge for the whole call, not just the
# mismatching site.
# ---------------------------------------------------------------------
import ast
import inspect
import linecache
import textwrap

import hipy
import hipy.compiler as compiler
import hipy.json_shapes as json_shapes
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


class _FindJsonLoadsCallSites(ast.NodeVisitor):
    """Collects, in source order, the argument variable name of every
    `json.loads(<name>)` call site in a function body. Only a call whose
    single argument is a bare local/parameter name is supported -- every
    UDFBench UDF that uses json.loads calls it directly on one of its own
    string parameters (`json.loads(jval)`, `json.loads(arg1)`, etc.), and
    restricting to that shape is what lets compile_speculative's
    dispatcher classify each call site's input by evaluating that one
    name, without needing to re-trace or re-evaluate an arbitrary
    expression. A call site with a more complex argument (a call, an
    attribute access, a literal, ...) raises NotImplementedError rather
    than being silently skipped or mishandled."""

    def __init__(self):
        self.names = []

    def visit_Call(self, node):
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=ast.Name(id="json"), attr="loads"):
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                    raise NotImplementedError(
                        "compile_speculative only supports json.loads(<parameter name>) "
                        f"call sites with a single bare-name argument; got: {ast.unparse(node)}")
                self.names.append(node.args[0].id)
        return node


def _find_json_loads_call_site_arg_names(pyfunc):
    src = textwrap.dedent(inspect.getsource(pyfunc))
    tree = ast.parse(src)
    finder = _FindJsonLoadsCallSites()
    finder.visit(tree)
    return finder.names


class _RewriteJsonLoads(ast.NodeTransformer):
    """Rewrites every `json.loads(<name>)` call in a function body to a
    plain attribute access `__pd_<name>.v{candidate_index}` -- reading
    the already-converted value for this candidate straight out of the
    shared parse-dispatch record `_make_parse_dispatch_loader` builds
    once per call site (see _make_variant, which adds `__pd_<name>` as
    an extra trailing parameter to the candidate function for exactly
    this purpose). This is a plain dot-attribute read, not a call: it
    compiles to a zero-cost std::get<...> on a std::tuple the dispatcher
    already built with one simdjson DOM parse -- no second parse, no
    exception machinery, for any candidate. Only matches calls whose
    callee is literally the attribute `loads` on a bare name `json` --
    exactly the shape every UDFBench UDF in this codebase uses (`import
    json` at module scope, `json.loads(...)` in the body); anything more
    exotic (aliased imports, `from json import loads`) isn't handled and
    is left untouched, which just means it won't be recognized as a
    candidate call site, not a correctness problem."""

    def __init__(self, candidate_index, pd_param_names):
        self.candidate_index = candidate_index
        self.pd_param_names = pd_param_names

    def visit_Call(self, node):
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=ast.Name(id="json"), attr="loads"):
                # _find_json_loads_call_site_arg_names already validated
                # (before this visitor ever runs) that every json.loads(...)
                # call site in this source has exactly one bare-name argument.
                arg_name = node.args[0].id
                pd_param = self.pd_param_names[arg_name]
                new_node = ast.Attribute(
                    value=ast.Name(id=pd_param, ctx=ast.Load()),
                    attr=f"v{self.candidate_index}",
                    ctx=ast.Load(),
                )
                return ast.copy_location(new_node, node)
        return node


_unique_id_counter = 0


def _next_unique_id():
    global _unique_id_counter
    _unique_id_counter += 1
    return _unique_id_counter


def _make_parse_dispatch_loader(candidate_types, unique_suffix):
    """Builds and returns (loader_hlc, field_names): loader_hlc is an
    HLCFunction wrapping
    `def <name>(s): return intrinsics.call_builtin("json.parse_dispatch", <record_type>, [s], attributes={"shapes": candidate_types})`,
    where <record_type> is a real hipy.internal_values._named_tuple.NamedTupleType
    (built directly here via json_shapes.hipy_type -- no traced source
    needed to construct it, see the type's own module docstring) with
    fields ["idx", "v0", "v1", ...]: `idx` is the position, in
    candidate_types, of the first (highest-priority) shape the actual
    JSON matches (or -1), and `v{i}` is the concretely-typed value for
    candidate_types[i] -- *all* computed from a single
    simdjson DOM parse in the generated C++ (see
    hipy/cppbackend/__init__.py's "json.parse_dispatch" case). Called
    exactly once per distinct json.loads(...) call-site argument name by
    compile_speculative, and the one resulting record is shared by the
    dispatcher's if/elif chain (compares `.idx`) and every surviving
    candidate (reads its own `.v{i}` field, see _RewriteJsonLoads) --
    so the input is parsed exactly once per call site, full stop."""
    from hipy.internal_values import _named_tuple
    import hipy.lib.builtins as hipy_builtins
    parsed_shapes = [json_shapes.parse_shape(s) for s in candidate_types]
    field_names = ["idx"] + [f"v{i}" for i in range(len(parsed_shapes))]
    element_types = [hipy_builtins.int.__hipy_create_type__()] + [
        json_shapes.hipy_type(s) for s in parsed_shapes]
    result_type = _named_tuple.NamedTupleType("ParseDispatchResult", field_names, element_types)
    fn_name = f"_json_parse_dispatch_{unique_suffix}"
    src = (
        f"def {fn_name}(s):\n"
        f"    return intrinsics.call_builtin('json.parse_dispatch', __pd_result_type, [s], "
        f"attributes={{'shapes': {candidate_types!r}}})\n"
    )
    # __pd_result_type is bound directly to the NamedTupleType instance
    # (a hipy.value.Type), not to any traced expression: Context.get_by_name
    # (hipy/context.py) has a `case Type(): return self.wrap(TypeValue(val))`
    # fallback that fires for exactly this -- a bare Name whose global
    # binding is itself already a Type instance -- which is what lets
    # intrinsics.call_builtin (whose return_type parameter accepts a
    # ValueHolder wrapping a TypeValue) receive it with no source-text
    # type-expression construction at all.
    import hipy.intrinsics as intrinsics
    g = {"intrinsics": intrinsics, "__pd_result_type": result_type}
    _exec_generated(src, f"<speculative-parse-dispatch:{fn_name}>", g)
    return HLCFunction(g[fn_name]), field_names


def _make_variant(pyfunc, shape_str, suffix, candidate_index, distinct_arg_names, pd_param_names):
    """Returns a new HLCFunction: a copy of pyfunc's source with every
    `json.loads(<name>)` call rewritten to the plain attribute read
    `__pd_<name>.v{candidate_index}` (see _RewriteJsonLoads -- no call,
    no re-parse), with one extra trailing parameter `__pd_<name>` added
    per distinct call-site argument name in the whole UDF (see
    compile_speculative), and renamed to `<original>_<suffix>` so it
    doesn't collide with the original or with other variants when they
    share a globals dict / compiled module. `shape_str` is unused for
    codegen here (the shared parse-dispatch record already holds every
    candidate's converted value); it's still validated for a clear error
    message and kept as a parameter for symmetry/debuggability."""
    json_shapes.parse_shape(shape_str)
    src = textwrap.dedent(inspect.getsource(pyfunc))
    tree = ast.parse(src)
    fn_def = tree.body[0]
    assert isinstance(fn_def, (ast.FunctionDef, ast.AsyncFunctionDef))
    fn_def.decorator_list = []
    new_name = f"{fn_def.name}_{suffix}"
    fn_def.name = new_name
    _RewriteJsonLoads(candidate_index, pd_param_names).visit(fn_def)
    for name in distinct_arg_names:
        fn_def.args.args.append(ast.arg(arg=pd_param_names[name]))
    ast.fix_missing_locations(tree)
    g = dict(pyfunc.__globals__)
    _exec_generated(ast.unparse(tree), f"<speculative:{new_name}>", g)
    return HLCFunction(g[new_name])


def _make_entry(name, callee_hlc, n_args, globals_base, distinct_arg_names=(), pd_loaders=None):
    """Generates (as real source text, exec'd with a globals dict that
    binds `callee_hlc`'s own name to the HLCFunction instance itself --
    matching the pattern every hand-written test entry point in this
    codebase uses, e.g. test_jaccard.py's
    `compiled_jaccard_scalar_variant_no_except = hipy.compiled_function(...)`
    followed by a zero-arg @hipy.compiled_function entry that calls it by
    name) a zero-arg HLCFunction that calls `callee_hlc` with n_args
    generic not_constant(...) string arguments, plus -- if
    `distinct_arg_names` is given -- one placeholder parse-dispatch
    record per name (built by calling that name's own loader from
    `pd_loaders` on a placeholder string), matching the extra `__pd_<name>`
    parameters `_make_variant` adds to every candidate. A plain Python
    closure can't be used here instead: HiPy's AST stager works from
    inspect.getsource() and resolves names through the traced function's
    __globals__ dict, so the callee (and each loader) has to be reachable
    as an actual global binding, not a captured local."""
    callee_name = callee_hlc.pyfunc.__name__
    g = dict(globals_base)
    g[callee_name] = callee_hlc
    g["not_constant"] = not_constant
    body_lines = []
    extra_call_args = []
    for arg_name in distinct_arg_names:
        loader_hlc, _ = pd_loaders[arg_name]
        loader_name = loader_hlc.pyfunc.__name__
        g[loader_name] = loader_hlc
        pd_var = f"__pd_{arg_name}"
        body_lines.append(f"    {pd_var} = {loader_name}(not_constant('{{}}'))")
        extra_call_args.append(pd_var)
    args_src = ", ".join(["not_constant('{}')"] * n_args + extra_call_args)
    body_lines.append(f"    return {callee_name}({args_src})")
    src = f"def {name}():\n" + "\n".join(body_lines) + "\n"
    _exec_generated(src, f"<speculative-entry:{name}>", g)
    return HLCFunction(g[name])


def _pretest_compiles(hlc_fn, n_args, globals_base, distinct_arg_names, pd_loaders):
    """Checks (strictly, fallback=False) whether hlc_fn -- called with
    n_args generic not_constant(...) string arguments plus one
    placeholder parse-dispatch record per distinct call-site argument
    name, matching every UDFBench UDF's signature (str in, str/float/...
    out) plus the extra `__pd_<name>` parameters _make_variant adds --
    compiles at all. Wrapped in its own zero-arg entry function and
    compiled the same way every other test in this codebase compiles a
    parameterized UDF: HiPy resolves a parameterized function's argument
    types from how it's *called*, not from an explicit arg_types list, so
    the only way to trace hlc_fn's body at all is to call it from within
    some entry point. The example arguments' content is irrelevant here
    -- only their static type (str, and the record type built by
    pd_loaders) matters for whether tracing succeeds -- so a placeholder
    string repeated n_args times, plus one placeholder record per name,
    is enough."""
    entry_hlc = _make_entry(f"__pretest_{hlc_fn.pyfunc.__name__}", hlc_fn, n_args, globals_base,
                             distinct_arg_names, pd_loaders)
    try:
        compiler.compile(entry_hlc, fallback=False, debug=False, optimize=False)
        return True
    except Exception:
        return False


def compile_speculative(pyfunc, candidate_types):
    """Builds and returns an HLCFunction for `pyfunc` (a plain, undecorated
    Python function whose body calls generic `json.loads(...)`) that
    dispatches, at runtime, across the given ordered list of candidate
    shapes -- strings in hipy/json_shapes.py's grammar ("list[str]",
    "dict[str,str]", "list[dict[str,list[str]]]", ... -- any nesting of
    str/list[...]/dict[str,...], not a fixed menu), ranked most-likely
    first -- trying each one that survives compilation, in that priority
    order, and falling back to the always-correct dynamic interpreter
    bridge if none of them fit the actual input.

    Use it exactly like `hipy.compiled_function` would be used on the
    generic version of the UDF: wrap the result's `.pyfunc` isn't needed
    by callers, the returned HLCFunction is called directly, e.g.
        my_udf = compile_speculative(my_udf_generic, ["list[str]", "dict[str,str]"])
        # then, in an entry point:
        print(my_udf(some_str_arg))

    Note on performance (not correctness): the dispatcher parses each
    `json.loads(...)` call site's input exactly once, up front (one
    simdjson DOM parse each, via the "json.parse_dispatch" builtin --
    see the module docstring), which directly returns *both* the
    *position* of the first (i.e. highest-priority) candidate in
    `candidate_types` the data actually matches (or -1) *and* the
    concretely-typed, already-converted value for every candidate shape
    -- all from that single parse. Because that position is this call's
    own priority ranking rather than a separate, fixed shape->tag table,
    candidate_types[0] (the caller's ranked-most-likely shape) is always
    checked first, compared against plain 0 -- no exceptions involved,
    and no shape->tag table to keep in sync with anything. Every
    surviving candidate then reads its own value back out of that same
    record via plain attribute access -- no second parse, ever, for any
    candidate, matching or not. An input that matches no candidate costs
    exactly one parse per call site before falling straight through to
    the dynamic interpreter bridge (which does its own, real json.loads
    as part of running the original UDF as genuine CPython).
    """
    n_args = len(inspect.signature(pyfunc).parameters)
    globals_base = dict(pyfunc.__globals__)

    call_site_arg_names = _find_json_loads_call_site_arg_names(pyfunc)
    if not call_site_arg_names:
        raise ValueError(f"{pyfunc.__name__} has no json.loads(...) call sites for compile_speculative to specialize")
    # Preserve first-occurrence order but parse each distinct argument
    # only once, even if it's passed to json.loads(...) more than once.
    distinct_arg_names = list(dict.fromkeys(call_site_arg_names))

    # Validate every candidate shape up front (raises json_shapes.ShapeError
    # with a clear message for anything outside str/list[...]/dict[str,...])
    # before doing any of the (comparatively expensive) per-candidate
    # compilation below.
    for shape in candidate_types:
        json_shapes.parse_shape(shape)

    # One shared parse-dispatch loader per distinct call-site argument
    # name (not per candidate): a single "json.parse_dispatch" builtin
    # call, given the *entire* candidate_types list, that parses that
    # name's input exactly once and returns a record with `.idx` plus one
    # `.v{i}` field per candidate in candidate_types -- reused by the
    # dispatcher's if/elif chain (below) and threaded into every
    # surviving candidate as an extra parameter (see _make_variant), so
    # that candidate's own json.loads(...) call sites become attribute
    # reads on it (see _RewriteJsonLoads) instead of a second parse.
    pd_param_names = {name: f"__pd_{name}" for name in distinct_arg_names}
    pd_loaders = {
        name: _make_parse_dispatch_loader(
            candidate_types, f"{pyfunc.__name__}_{name}_{_next_unique_id()}")
        for name in distinct_arg_names
    }

    surviving = []
    for i, shape in enumerate(candidate_types):
        hlc = _make_variant(pyfunc, shape, f"mode{i}", i, distinct_arg_names, pd_param_names)
        if _pretest_compiles(hlc, n_args, globals_base, distinct_arg_names, pd_loaders):
            surviving.append((i, shape, hlc))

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
    for name in distinct_arg_names:
        loader_name = pd_loaders[name][0].pyfunc.__name__
        lines.append(f"    {pd_param_names[name]} = {loader_name}({name})")

    orig_arg_list = ", ".join([pyfunc.__name__] + arg_names)
    extra_arg_list = ", ".join(pd_param_names[name] for name in distinct_arg_names)
    if not surviving:
        # No candidate compiled at all: still parse every call site
        # above (matching what a surviving-candidate dispatcher would
        # cost on its way to the default leaf), then always bridge.
        lines.append(f"    return _force_python_call({orig_arg_list})")
    else:
        for pos, (i, shape, hlc) in enumerate(surviving):
            cond = " and ".join(f"{pd_param_names[name]}.idx == {i}" for name in distinct_arg_names)
            keyword = "if" if pos == 0 else "elif"
            lines.append(f"    {keyword} {cond}:")
            call_args = arg_list + (f", {extra_arg_list}" if extra_arg_list else "")
            lines.append(f"        return {hlc.pyfunc.__name__}({call_args})")
        lines.append("    else:")
        lines.append(f"        return _force_python_call({orig_arg_list})")
    dispatcher_src = "\n".join(lines)

    g = dict(globals_base)
    for name in distinct_arg_names:
        g[pd_loaders[name][0].pyfunc.__name__] = pd_loaders[name][0]
    for i, shape, hlc in surviving:
        g[hlc.pyfunc.__name__] = hlc
    g[pyfunc.__name__] = orig_hlc
    g["_force_python_call"] = _force_python_call
    _exec_generated(dispatcher_src, f"<speculative-dispatch:{pyfunc.__name__}>", g)
    dispatch_fn = g[dispatch_name]

    result = HLCFunction(dispatch_fn)
    result.surviving_candidate_types = [shape for i, shape, hlc in surviving]
    return result


# ---------------------------------------------------------------------
# compile_typed: speculate on one type, check on read, fall back by flag.
#
# compile_speculative above converts the whole document to one of the candidate shapes up
# front and falls back to CPython from inside the compiled code. compile_typed is the
# lighter protocol for a caller that can run the fallback itself (the DuckDB wrapper):
#
#   * `json.loads(...)` returns a typed handle into the parsed document
#     (hipy/lib/json.py's json_list/json_dict) -- nothing is converted or checked up front;
#   * every read through a handle checks just the value it touches; a value that does not
#     have the speculated type sets the "fallback requested" flag
#     (cppbackend/builtin_commons.h) and yields an empty stand-in;
#   * the caller checks the flag after the call and, if it is set, discards the result and
#     runs the original UDF in CPython.
#
# So a compiled result is only ever used when everything the UDF read had the speculated type
# -- in which case CPython would have computed the same thing -- and parts of the document
# the UDF does not read cannot matter. Which parts are read is decided by running the code,
# not by an analysis: a UDF that only looks at the first element only has its first element
# checked.
# ---------------------------------------------------------------------
class _RewriteJsonLoadsToLoader(ast.NodeTransformer):
    """json.loads(<expr>) -> <loader_name>(<expr>); counts the call sites."""

    def __init__(self, loader_name):
        self.loader_name = loader_name
        self.count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=ast.Name(id="json"), attr="loads") if len(node.args) == 1 and not node.keywords:
                self.count += 1
                node.func = ast.copy_location(ast.Name(id=self.loader_name, ctx=ast.Load()), node.func)
        return node


def compile_typed(pyfunc, shape):
    """Returns an HLCFunction with `pyfunc`'s signature in which every `json.loads(x)` is
    speculated to return `shape` (hipy/json_shapes.py's grammar: "list[str]",
    "list[dict[str,str]]", "dict[str,list[str]]", ...).

    The result follows the flag protocol described above: after calling it the caller must
    check builtin::hipy_take_fallback() and, if set, ignore the returned value (or exception)
    and call `pyfunc` itself. The DuckDB wrapper (hipy.cppbackend.write_duckdb_bench) does
    exactly that; `.python_fallback` is what tells hipy.compiler.compile to set it up.
    """
    import hipy.intrinsics as intrinsics
    import hipy.lib.json as hipy_json
    parsed = json_shapes.parse_shape(shape)
    uid = _next_unique_id()
    loader_name = f"__json_loads_typed_{uid}"
    loader_src = (
        f"def {loader_name}(s):\n"
        f"    return intrinsics.call_builtin('json.loads_handle', __json_handle_type, [s], "
        f"attributes={{'root': {('list' if parsed[0] == 'list' else 'dict')!r}}})\n"
    )
    loader_globals = {"intrinsics": intrinsics, "__json_handle_type": hipy_json.handle_type(parsed)}
    _exec_generated(loader_src, f"<typed-json-loads:{loader_name}>", loader_globals)

    tree = ast.parse(textwrap.dedent(inspect.getsource(pyfunc)))
    fn_def = tree.body[0]
    assert isinstance(fn_def, (ast.FunctionDef, ast.AsyncFunctionDef))
    fn_def.decorator_list = []
    fn_def.name = f"{fn_def.name}__typed"
    rewriter = _RewriteJsonLoadsToLoader(loader_name)
    rewriter.visit(fn_def)
    if rewriter.count == 0:
        raise ValueError(f"{pyfunc.__name__} has no json.loads(...) call for compile_typed to specialize")
    ast.fix_missing_locations(tree)
    g = dict(pyfunc.__globals__)
    g[loader_name] = HLCFunction(loader_globals[loader_name])
    _exec_generated(ast.unparse(tree), f"<typed:{fn_def.name}:{uid}>", g)
    hlc = HLCFunction(g[fn_def.name])
    hlc.python_fallback = pyfunc
    return hlc
