# ---------------------------------------------------------------------
# Speculative typing of json.loads: compile_typed.
#
# Real json.loads can return str/int/float/bool/None/list/dict depending on content, but HiPy
# has no union type to give that a single static C++ type. compile_typed compiles a UDF as if
# every `json.loads(...)` in it returned one given type (hipy/json_shapes.py's grammar:
# "list[str]", "list[dict[str,str]]", "dict[str,list[str]]", ...), and leaves every row where
# that turns out to be wrong to CPython:
#
#   * `json.loads(...)` returns a typed handle into the parsed document
#     (hipy/lib/json.py's json_list/json_dict) -- nothing is converted or checked up front;
#   * every read through a handle checks just the value it touches; a value that does not
#     have the speculated type sets the "fallback requested" flag
#     (cppbackend/builtin_commons.h) and yields an empty stand-in;
#   * the caller checks the flag after the call and, if it is set, discards the result and
#     runs the original UDF in CPython (the DuckDB wrapper, hipy.cppbackend.write_duckdb_bench,
#     does exactly that).
#
# So a compiled result is only ever used when everything the UDF read had the speculated type
# -- in which case CPython would have computed the same thing -- and parts of the document
# the UDF does not read cannot matter. Which parts are read is decided by running the code,
# not by an analysis: a UDF that only looks at the first element only has its first element
# checked (and a loop that returns from its body stops there).
# ---------------------------------------------------------------------
import ast
import inspect
import linecache
import textwrap

import hipy.json_shapes as json_shapes
from hipy.function import HLCFunction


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


_unique_id_counter = 0


def _next_unique_id():
    global _unique_id_counter
    _unique_id_counter += 1
    return _unique_id_counter


_DUMPS_NAME = "__hipy_json_dumps_annotated"
# the json.dumps argument types HiPy compiles (hipy/lib/json.py's dumps_list_str)
DUMPS_TYPES = {"list[str]"}


class _RewriteJsonLoadsToLoader(ast.NodeTransformer):
    """json.loads(<expr>) -> <loader_name>(<expr>) (if loader_name is given) and
    json.dumps(<expr>) -> the annotated json.dumps (if dumps is True); counts the call sites.
    Plain json.loads / json.dumps do not compile (hipy/lib/json.py): only these rewritten,
    annotated calls do."""

    def __init__(self, loader_name, dumps=True):
        self.loader_name = loader_name
        self.dumps = dumps
        self.count = 0
        self.dumps_count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=ast.Name(id="json"), attr="loads") if (
                    self.loader_name and len(node.args) == 1 and not node.keywords):
                self.count += 1
                node.func = ast.copy_location(ast.Name(id=self.loader_name, ctx=ast.Load()), node.func)
            case ast.Attribute(value=ast.Name(id="json"), attr="dumps") if (
                    self.dumps and len(node.args) == 1 and not node.keywords):
                self.dumps_count += 1
                node.func = ast.copy_location(ast.Name(id=_DUMPS_NAME, ctx=ast.Load()), node.func)
        return node


def _bind_dumps(g):
    import hipy.lib.json as hipy_json
    g[_DUMPS_NAME] = hipy_json.dumps_list_str


def compile_dumps_typed(pyfunc, dumps_type):
    """An HLCFunction with `pyfunc`'s signature in which every `json.dumps(x)` is annotated: `x`
    has type `dumps_type` (one of DUMPS_TYPES) -- for a UDF that serializes but never parses
    JSON (UDFBench's jpack), whose json.dumps compile_typed has no json.loads type to go by.
    The argument's type is static, so this needs no guard: an argument of another type is a
    compile-time error."""
    if dumps_type not in DUMPS_TYPES:
        raise ValueError(f"json.dumps of {dumps_type!r} is not compiled (only {sorted(DUMPS_TYPES)})")
    uid = _next_unique_id()
    tree = ast.parse(textwrap.dedent(inspect.getsource(pyfunc)))
    fn_def = tree.body[0]
    fn_def.decorator_list = []
    fn_def.name = f"{fn_def.name}__dumps_typed"
    rewriter = _RewriteJsonLoadsToLoader(None)
    rewriter.visit(fn_def)
    if rewriter.dumps_count == 0:
        raise ValueError(f"{pyfunc.__name__} has no json.dumps(...) call to annotate")
    ast.fix_missing_locations(tree)
    g = dict(pyfunc.__globals__)
    _bind_dumps(g)
    _exec_generated(ast.unparse(tree), f"<dumps-typed:{fn_def.name}:{uid}>", g)
    return HLCFunction(g[fn_def.name])


def compile_typed(pyfunc, shape):
    """Returns an HLCFunction with `pyfunc`'s signature in which every `json.loads(x)` is
    speculated to return `shape` (hipy/json_shapes.py's grammar: "list[str]",
    "list[dict[str,str]]", "dict[str,list[str]]", ...).

    The result follows the flag protocol described at the top of this module: after calling it the caller must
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
    _bind_dumps(g)      # (json.dumps of what the typed json.loads results become)
    g[loader_name] = HLCFunction(loader_globals[loader_name])
    _exec_generated(ast.unparse(tree), f"<typed:{fn_def.name}:{uid}>", g)
    hlc = HLCFunction(g[fn_def.name])
    hlc.python_fallback = pyfunc
    return hlc


def compile_typed_multi(pyfunc, shapes):
    """compile_typed for several candidate types, most likely first (the LLM's top predictions):
    one typed body per type, each following the flag protocol. The result calls the first body;
    if that requests the fallback (its type did not fit the row), it discards the answer and
    calls the next, and so on; only the last body's fallback request reaches the caller (and
    with it CPython). A row costs one body when the first type fits -- the common case -- and
    one failed parse per type skipped otherwise. Bodies whose type does not compile for this
    UDF are dropped (`.dropped_types`); with one type left this is compile_typed itself."""
    import hipy.intrinsics as intrinsics
    if isinstance(shapes, str):
        shapes = [shapes]
    bodies, dropped = [], {}
    for shape in shapes:
        try:
            bodies.append((shape, compile_typed(pyfunc, shape)))
        except Exception as e:      # (a type the UDF's code cannot be traced with)
            dropped[shape] = f"{type(e).__name__}: {e}"
    if not bodies:
        raise ValueError(f"{pyfunc.__name__}: none of the types {shapes} compiles: {dropped}")
    if len(bodies) == 1:
        hlc = bodies[0][1]
        hlc.dropped_types = dropped
        hlc.types = [bodies[0][0]]
        return hlc
    params = list(inspect.signature(pyfunc).parameters)
    uid = _next_unique_id()
    name = f"{pyfunc.__name__}__typed_multi{uid}"
    g = {"__take_fallback": intrinsics.take_fallback_retry, "__take_null": intrinsics.take_null}
    args = ", ".join(params)
    lines = [f"def {name}({args}):"]
    indent = "    "
    for i, (_, body) in enumerate(bodies):
        g[f"__t{i}"] = body
        if i == 0:
            lines.append(f"{indent}__hipy_returned = __t0({args})")
        else:
            lines.append(f"{indent}if __take_fallback():")
            indent += "    "
            lines.append(f"{indent}__take_null()")
            lines.append(f"{indent}__hipy_returned = __t{i}({args})")
    lines.append(f"    return __hipy_returned")
    _exec_generated("\n".join(lines) + "\n", f"<typed-multi:{name}>", g)
    hlc = HLCFunction(g[name])
    hlc.python_fallback = pyfunc
    hlc.dropped_types = dropped
    hlc.types = [s for s, _ in bodies]
    return hlc


# ---------------------------------------------------------------------
# Shape specialization: compile_shaped.
#
# compile_shaped(pyfunc, {"arg": r"\d{4}-\d{2}-\d{2}"}) returns a function with pyfunc's signature
# that checks each predicted argument against its shape (hipy/lib/shaped.py: a fixed-length
# regex) and calls
#
#   * the UDF traced with those arguments as shaped_str values -- the fast path, where every
#     operation the shape decides is folded at compile time -- when they all match, and
#   * the UDF compiled as usual -- the generic path -- otherwise.
#
# Both are compiled code; the fallback of a shape guard is the generic path, not CPython. The
# result follows the flag protocol too (`python_fallback`), so a row the generic path cannot
# answer exactly still goes to CPython, as in compile_typed.
# ---------------------------------------------------------------------
def compile_shaped(pyfunc, shapes, inner=None, fold=True):
    """`shapes`: {argument name: fixed-length regex, or a list of them -- tried in order, each
    behind its own guard, e.g. a date column written two ways}. `inner`: the HLCFunction every
    path calls (e.g. compile_typed's result, to combine a JSON type with a shape); default:
    pyfunc itself. Each combination of one shape per shaped argument is a fast path; an
    argument that matches none takes the generic path. `fold=False` (the paper's progressive
    measurement only): the guards, but the fast path gets the plain string -- nothing about its
    layout is folded into the code."""
    import itertools
    import hipy.lib.shaped as shaped
    params = list(inspect.signature(pyfunc).parameters)
    for a in shapes:
        if a not in params:
            raise ValueError(f"{pyfunc.__name__} has no argument {a!r}")
    options = {a: [r] if isinstance(r, str) else list(r) for a, r in shapes.items()}
    uid = _next_unique_id()
    name = f"{pyfunc.__name__}__shaped{uid}"
    import hipy.intrinsics as intrinsics
    g = {"__udf": inner if inner is not None else HLCFunction(pyfunc), "__miss": intrinsics.forced_guard_miss}
    shaped_params = [a for a in params if a in options]
    lines = [f"def {name}({', '.join(params)}):"]
    for combo in itertools.product(*(range(len(options[a])) for a in shaped_params)):
        chosen = dict(zip(shaped_params, combo))
        checks, fast_args = [], []
        for a in params:
            if a in chosen:
                k = f"{a}_{chosen[a]}"
                parsed = shaped.parse_shape(options[a][chosen[a]])
                g[f"__ok_{k}"] = shaped.guard(parsed)          # (already HLCFunctions: hipy.raw)
                g[f"__as_{k}"] = shaped.as_shaped(parsed)
                checks.append(f"__ok_{k}({a})")
                fast_args.append(f"__as_{k}({a})" if fold else a)
            else:
                fast_args.append(a)
        # (the guard runs first: a forced miss -- the sweep only -- pays for it, then fails)
        lines.append(f"    if {' and '.join(checks)} and not __miss():")
        lines.append(f"        return __udf({', '.join(fast_args)})")
    lines.append(f"    return __udf({', '.join(params)})")
    src = "\n".join(lines) + "\n"
    _exec_generated(src, f"<shaped:{name}>", g)
    hlc = HLCFunction(g[name])
    hlc.python_fallback = pyfunc
    # Each fast path on its own, without its guard: (the shapes it was traced for, by argument
    # position; the function). A build that runs a whole chunk of rows at once
    # (cppbackend.generate_duckdb_wrapper's shape_fast) checks the shapes itself and calls this
    # directly on the rows that have them, and the generic path on its own (`shape_generic`, again
    # without the guards) on the rows that do not.
    hlc.shape_fast, hlc.shape_generic = [], None
    if fold:
        for k, combo in enumerate(itertools.product(*(range(len(options[a])) for a in shaped_params))):
            chosen = dict(zip(shaped_params, combo))
            fast_name = f"{name}__fast{k}"
            fast_args = [f"__as_{a}_{chosen[a]}({a})" if a in chosen else a for a in params]
            fsrc = f"def {fast_name}({', '.join(params)}):\n    return __udf({', '.join(fast_args)})\n"
            _exec_generated(fsrc, f"<shaped:{fast_name}>", g)
            fast = HLCFunction(g[fast_name])
            fast.python_fallback = pyfunc
            by_position = {params.index(a): shaped.parse_shape(options[a][chosen[a]]) for a in chosen}
            hlc.shape_fast.append((by_position, fast))
        generic_name = f"{name}__generic"
        args = ", ".join(params)
        _exec_generated(f"def {generic_name}({args}):\n    return __udf({args})\n", f"<shaped:{generic_name}>", g)
        hlc.shape_generic = HLCFunction(g[generic_name])
        hlc.shape_generic.python_fallback = pyfunc
    return hlc
