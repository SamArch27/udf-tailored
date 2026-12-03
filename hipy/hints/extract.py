# ---------------------------------------------------------------------
# The AST extractor: the program features of a UDF that its declared
# types cannot resolve, each one a place a hint can be about.
#
#   dynamic calls       calls to functions whose result type depends on the input *value*
#                       (json.loads), or whose argument type has to be known to compile them
#                       (json.dumps): a hint gives json.loads's likely result types
#   string arguments    the UDF's str parameters, with the operations applied to each
#                       (s.rfind, s[a:b], int(...), ...): a hint gives the argument's likely
#                       shape, a fixed-width regex
#   static structures   constant sets and dicts the UDF reads (a hint gives the share of lookups
#                       each key gets) and constant regex patterns (compiled ahead of time, no
#                       hint needed)
#
# This is a source-level analysis, for deciding what to ask the hint predictor and for
# validating its answer. The compiler checks again on its own IR: structure specialization only
# rewrites a table its read-only analysis proves is never modified.
# ---------------------------------------------------------------------
import ast
import inspect
import linecache
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional

# module.function -> what a hint about a call to it predicts
DYNAMIC_FUNCTIONS = {"json.loads": "result type", "json.dumps": "argument type"}

# calls on a set/dict/list that modify it
_MUTATORS = {"add", "update", "remove", "discard", "pop", "popitem", "clear", "setdefault", "append",
             "extend", "insert", "sort", "reverse", "intersection_update", "difference_update",
             "symmetric_difference_update", "__setitem__", "__delitem__"}

# re functions whose first argument is a pattern
_RE_FUNCTIONS = {"compile", "match", "fullmatch", "search", "findall", "finditer", "sub", "subn", "split"}

# builtins whose application to a string argument is worth reporting
_BUILTINS = {"int", "float", "len", "str", "bool", "ord", "list", "set", "sorted"}

# str methods whose result is a string or a list of strings (what is done to it is reported too)
_STR_RESULTS = {"lower", "upper", "casefold", "strip", "lstrip", "rstrip", "replace", "title", "capitalize",
                "swapcase", "zfill", "ljust", "rjust", "center", "split", "rsplit", "splitlines", "partition",
                "rpartition", "removeprefix", "removesuffix", "expandtabs"}


@dataclass
class DynamicCall:
    function: str               # "json.loads" | "json.dumps"
    lineno: int                 # in the module's source
    code: str                   # the call as written

    def to_dict(self):
        return {"function": self.function, "predict": DYNAMIC_FUNCTIONS[self.function],
                "line": self.lineno, "code": self.code}


@dataclass
class StringArgument:
    name: str
    operations: List[str] = field(default_factory=list)   # in order of first use

    def to_dict(self):
        return {"name": self.name, "operations": list(self.operations)}


@dataclass
class StaticStructure:
    kind: str                   # "set" | "dict" | "regex"
    name: Optional[str]         # the variable it is bound to (None: a pattern used in place)
    lineno: int                 # in the module's source
    keys: list = field(default_factory=list)       # set/dict: its constant keys
    pattern: Optional[str] = None                  # regex: its pattern
    read_only: bool = True      # set/dict: never modified (as far as the source shows)

    def to_dict(self, max_keys=None):
        d = {"kind": self.kind, "name": self.name, "line": self.lineno}
        if self.kind == "regex":
            d["pattern"] = _plain(self.pattern)
        else:
            d["read_only"] = self.read_only
            d["size"] = len(self.keys)
            d["keys"] = [_plain(k) for k in (self.keys if max_keys is None else self.keys[:max_keys])]
        return d


def _plain(v):
    """v as a JSON value: str, number, bool, None as they are, anything else (bytes, tuple) as
    its repr."""
    return v if v is None or isinstance(v, (str, int, float, bool)) else repr(v)


@dataclass
class Features:
    name: str                   # the UDF's name, for the predictor
    function: str               # the Python function's name
    source: str                 # what the extraction read: the UDF (with the comments above it)
                                # and the module-level definitions it uses
    dynamic_calls: List[DynamicCall] = field(default_factory=list)
    string_arguments: List[StringArgument] = field(default_factory=list)
    static_structures: List[StaticStructure] = field(default_factory=list)

    def calls_to(self, function):
        return [c for c in self.dynamic_calls if c.function == function]

    def string_argument(self, name):
        return next((a for a in self.string_arguments if a.name == name), None)

    def lookup_tables(self):
        """The constant sets and dicts a hot-key hint can be about."""
        return [s for s in self.static_structures if s.kind in ("set", "dict") and s.read_only]

    def to_dict(self, max_keys=None):
        return {"name": self.name, "function": self.function,
                "dynamic_calls": [c.to_dict() for c in self.dynamic_calls],
                "string_arguments": [a.to_dict() for a in self.string_arguments],
                "static_structures": [s.to_dict(max_keys) for s in self.static_structures]}


# ---------------------------------------------------------------------
def extract(pyfunc, name=None, string_args=None, source=None):
    """The Features of the UDF `pyfunc`. `name`: what the predictor knows it by (default: the
    function's name). `string_args`: the names of its arguments that are strings (default: those
    annotated `str`). `source`: the text of the module that defines it, if the one Python has
    (linecache, the file) is not the one to read -- e.g. without its comments."""
    if source is None:
        filename = pyfunc.__code__.co_filename
        source = "".join(linecache.getlines(filename)) or textwrap.dedent(inspect.getsource(pyfunc))
        lineno = pyfunc.__code__.co_firstlineno
    else:
        lineno = None
    return extract_source(source, pyfunc.__name__, name=name, string_args=string_args, lineno=lineno)


def extract_source(source, function, name=None, string_args=None, lineno=None):
    """extract() on the text of a module: the Features of its function `function` (the one
    defined at line `lineno`, if given: the first decorator's line or the `def`'s)."""
    module = ast.parse(source)
    fn = _find_function(module, function, lineno)
    if fn is None:
        raise ValueError(f"no function {function!r} in the source")
    parents = _parents(module)
    imports = _module_aliases(module, fn)
    lines = source.splitlines()

    # (the module-level names the UDF reads, and where each is bound)
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    top_level = [s for s in module.body if s is not fn]
    referenced = [s for s in top_level if _binds(s) & used]

    features = Features(name=name or function, function=function,
                        source=_udf_source(lines, fn, referenced, module))
    features.dynamic_calls = _dynamic_calls(fn, imports, source)
    features.string_arguments = _string_arguments(fn, parents, string_args, imports)
    features.static_structures = _static_structures(module, fn, referenced, imports, parents)
    return features


# ---------------------------------------------------------------------
def _find_function(module, function, lineno):
    candidates = [n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == function]
    if lineno is not None:
        for n in candidates:
            first = min([n.lineno] + [d.lineno for d in n.decorator_list])
            if lineno in (first, n.lineno):
                return n
    top = [n for n in candidates if n in module.body]
    return (top or candidates or [None])[0]


def _parents(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _binds(stmt):
    """The names a top-level statement binds."""
    out = set()
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        out.add(stmt.name)
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        out.update((a.asname or a.name).split(".")[0] for a in stmt.names)
    elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for t in targets:
            out.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
    return out


def _module_aliases(module, fn):
    """{local name: dotted name} for the imports of the module and of the UDF itself:
    `import json` -> {"json": "json"}, `from json import loads as l` -> {"l": "json.loads"}."""
    out = {}
    for node in list(module.body) + list(ast.walk(fn)):
        if isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def _dotted(expr, imports):
    """`json.loads` / `loads` (imported from json) -> "json.loads"; anything else None."""
    if isinstance(expr, ast.Name):
        return imports.get(expr.id)
    if isinstance(expr, ast.Attribute):
        base = _dotted(expr.value, imports)
        return f"{base}.{expr.attr}" if base else None
    return None


def _udf_source(lines, fn, referenced, module):
    """The UDF as the predictor reads it: the module-level definitions it uses (imports,
    constants, helpers), then the comment lines right above it, then the UDF itself."""
    parts = []
    for stmt in referenced:
        parts.append("\n".join(lines[stmt.lineno - 1:stmt.end_lineno]))
    first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
    start = first - 1
    while start > 0 and (lines[start - 1].lstrip().startswith("#") or not lines[start - 1].strip()):
        start -= 1
    while start < first - 1 and not lines[start].strip():
        start += 1
    parts.append("\n".join(lines[start:fn.end_lineno]))
    return "\n\n".join(parts) + "\n"


def _dynamic_calls(fn, imports, source):
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            target = _dotted(node.func, imports)
            if target in DYNAMIC_FUNCTIONS:
                out.append(DynamicCall(target, node.lineno, ast.get_source_segment(source, node) or ast.unparse(node)))
    return sorted(out, key=lambda c: (c.lineno, c.code))


def _string_arguments(fn, parents, string_args, imports):
    params = [a for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
    if params and params[0].arg == "self":
        params = params[1:]
    if string_args is None:
        names = [a.arg for a in params if isinstance(a.annotation, ast.Name) and a.annotation.id == "str"]
    else:
        names = [a.arg for a in params if a.arg in set(string_args)]
    out = []
    for arg in names:
        ops = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id == arg and isinstance(node.ctx, ast.Load):
                for op in _operations(node, parents, imports):
                    if op not in ops:
                        ops.append(op)
        out.append(StringArgument(arg, ops))
    return out


def _operations(node, parents, imports):
    """The operations applied to a string-valued expression and, through slicing, indexing and
    the str methods that give strings (or lists of them), to what is derived from it:
    `int(s[s.rfind('-')+1:])` gives "slice", "int" for the outer `s` and "rfind" for the inner
    one; `json.loads(s)` gives "json.loads"."""
    out, expr = [], node
    for _ in range(8):
        parent = parents.get(expr)
        if isinstance(parent, ast.Subscript) and parent.value is expr:
            out.append("slice" if isinstance(parent.slice, ast.Slice) else "index")
            expr = parent
        elif isinstance(parent, ast.Subscript) and parent.slice is expr:
            out.append("key")       # (looked up in a dict: d[s])
            break
        elif isinstance(parent, ast.Attribute) and parent.value is expr:
            call = parents.get(parent)
            out.append(parent.attr)
            if isinstance(call, ast.Call) and call.func is parent and parent.attr in _STR_RESULTS:
                expr = call         # (still a string, or a list of them: follow it)
            else:
                break
        elif isinstance(parent, ast.Call) and expr in parent.args:
            target = parent.func.id if isinstance(parent.func, ast.Name) and parent.func.id in _BUILTINS \
                else _dotted(parent.func, imports)
            if target:
                out.append(target)
            break
        elif isinstance(parent, ast.Compare):
            ops = parent.ops if parent.left is expr else [parent.ops[parent.comparators.index(expr)]]
            for op in ops:
                out.append("in" if isinstance(op, (ast.In, ast.NotIn)) else "compare")
            break
        elif isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.BoolOp)) or \
                (isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not)):
            if getattr(parent, "test", expr) is expr or isinstance(parent, (ast.BoolOp, ast.UnaryOp)):
                out.append("truth")
            break
        elif isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add):
            out.append("concat")
            break
        else:
            break
    return out


def _constant_keys(value):
    """(kind, [keys]) if `value` builds a constant set or dict, else None:
    {..}, {k: v, ..}, set([..]) / set((..)) / set({..}) / frozenset(..)."""
    try:
        if isinstance(value, ast.Set):
            return "set", [ast.literal_eval(e) for e in value.elts]
        if isinstance(value, ast.Dict):
            if any(k is None for k in value.keys):
                return None
            return "dict", [ast.literal_eval(k) for k in value.keys]
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and \
                value.func.id in ("set", "frozenset") and len(value.args) == 1 and not value.keywords and \
                isinstance(value.args[0], (ast.List, ast.Tuple, ast.Set)):
            return "set", [ast.literal_eval(e) for e in value.args[0].elts]
    except ValueError:      # (an element that is not a constant)
        return None
    return None


def _is_read_only(name, scope, parents):
    """No statement in `scope` modifies `name`'s value: no mutating method call, no item
    assignment or deletion, no augmented assignment, no rebinding after the first, not handed to
    another function (which could modify it)."""
    stores = 0
    for node in ast.walk(scope):
        if isinstance(node, ast.Global) and name in node.names:
            return False
        if not (isinstance(node, ast.Name) and node.id == name):
            continue
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            stores += 1
            if stores > 1 or isinstance(parents.get(node), ast.AugAssign):
                return False
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.attr in _MUTATORS:
            return False
        if isinstance(parent, ast.Subscript) and isinstance(parent.ctx, (ast.Store, ast.Del)):
            return False
        if isinstance(parent, ast.Call) and node in parent.args + [k.value for k in parent.keywords]:
            if not (isinstance(parent.func, ast.Name) and parent.func.id in ("len", "sorted", "list", "set",
                                                                              "frozenset", "tuple", "iter")):
                return False
    return True


def _static_structures(module, fn, referenced, imports, parents):
    out = []
    # constant sets and dicts: bound at module level (and read by the UDF) or inside the UDF
    for stmt in list(referenced) + [n for n in ast.walk(fn) if n is not fn]:
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is None:
            continue
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        found = _constant_keys(stmt.value)
        if found is None:
            continue
        kind, keys = found
        name = targets[0].id
        scope = module if stmt in referenced else fn
        out.append(StaticStructure(kind, name, stmt.lineno, keys=keys,
                                   read_only=_is_read_only(name, scope, parents)))
    # constant regex patterns: re.compile(p) bound to a name, or p used in place (re.findall(p, s))
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and \
                isinstance(node.args[0].value, (str, bytes)):
            target = _dotted(node.func, imports)
            if target and target.startswith("re.") and target[3:] in _RE_FUNCTIONS:
                parent = parents.get(node)
                bound = parent.targets[0].id if isinstance(parent, ast.Assign) and len(parent.targets) == 1 \
                    and isinstance(parent.targets[0], ast.Name) and target == "re.compile" else None
                out.append(StaticStructure("regex", bound, node.lineno, pattern=node.args[0].value))
    return sorted(out, key=lambda s: (s.lineno, s.kind))
