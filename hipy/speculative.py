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
    g[loader_name] = HLCFunction(loader_globals[loader_name])
    _exec_generated(ast.unparse(tree), f"<typed:{fn_def.name}:{uid}>", g)
    hlc = HLCFunction(g[fn_def.name])
    hlc.python_fallback = pyfunc
    return hlc
