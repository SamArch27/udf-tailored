# ---------------------------------------------------------------------
# A shape fast path's string arguments as std::string_view, and whether the fast path can do
# anything but return a value.
#
# hipy.speculative.compile_shaped builds each fast path as a function of its own (shape_fast),
# which cppbackend.generate_duckdb_wrapper calls on every row of a chunk that has the predicted
# shapes. There the arguments are DuckDB's own strings: taking them as std::string_view, the
# fast path reads them in place, with no copy per row.
#
# mark_arg_views(module, entry, positions) does that when it is sound: every use of each of
# those arguments -- followed into the try/except bodies and loop bodies it is captured by, and
# into those functions' own parameters -- only reads it during the call (view_analysis's
# _VIEW_SAFE_ARG: the read-only string builtins, the shape operations). Then the arguments, and
# every parameter they reach, become StringType(view=True); a caller that still passes a
# std::string converts implicitly. Any other use (returned, stored, passed to a call, merged by
# an if/else) leaves everything as it was and returns False: the wrapper then copies the
# argument into a buffer, as for every other UDF.
#
# output_layout(module, entry, shapes): for a fast path whose result is a string put together from
# constant strings and fixed slices of its shaped arguments (cleandate's
# `pubdate_split[0] + "/" + ...`), that layout -- a list of ("lit", bytes) and ("arg", position,
# start, end) pieces -- so the wrapper writes the result straight into DuckDB's result vector
# instead of building a std::string and copying it there.
#
# fast_path_is_pure(module, entry): no operation reachable from the fast path can set the null
# flag, request the Python fallback or throw -- only the operations in _PURE (and a try/except
# whose body is made only of those, whose except never runs). The wrapper then calls the fast
# path with none of the per-row flag bookkeeping, no try block, nothing to check after it.
# ---------------------------------------------------------------------
import hipy.ir as ir
from hipy.opt.escape_analysis import _all_ops, _ModuleIndex
from hipy.opt.view_analysis import _VIEW_SAFE_ARG, _ELEMENT_INSERTS


def mark_arg_views(module: ir.Module, entry: str, positions) -> bool:
    fn = module.func(entry)
    idx = _ModuleIndex.build(module)
    params = []          # every value to become a view: the arguments and the parameters they reach

    def safe(v, seen):
        for op in idx.uses_by_value.get(v, []):
            if isinstance(op, ir.IfElse):
                continue            # (the flattened uses of its branches, checked on their own)
            if isinstance(op, ir.FunctionRef) and op.closure is v:
                # captured by a try/except or loop body: its closure is its last parameter
                p = op.func.args[-1]
                if p not in seen:
                    if not isinstance(p.type, ir.StringType) or not safe(p, seen | {p}):
                        return False
                    params.append(p)
                continue
            if isinstance(op, ir.CallBuiltin) and op.name not in _ELEMENT_INSERTS:
                at = [i for i, a in enumerate(op.args) if a is v]
                if at and all(i in _VIEW_SAFE_ARG.get(op.name, ()) for i in at):
                    continue
            return False
        return True

    for i in positions:
        a = fn.args[i]
        if not isinstance(a.type, ir.StringType) or not safe(a, {a}):
            return False
        params.append(a)
    for p in params:
        p.type = ir.StringType(view=True)
        owner = p.producer                  # (a parameter's producer is its function)
        if isinstance(owner, ir.Function):
            owner.arg_types[owner.args.index(p)] = p.type
    # (a FunctionRef's type spells its function's parameter types and its closure's type)
    for f in module.block.ops:
        for op in _all_ops(f.body):
            if isinstance(op, ir.FunctionRef):
                op.return_type = ir.FunctionRefType(op.func, op.closure.type if op.closure is not None else None)
                op.result.type = op.return_type
    return True


# operations that cannot fail, set the null flag or request the fallback
_PURE = {
    "shape.digits_to_int", "shape.matches",
    "scalar.string.substr", "scalar.string.concatenate", "scalar.string.concat_n", "scalar.string.length",
    "scalar.string.char_length",
    "scalar.string.compare.eq", "scalar.string.compare.neq",
    "scalar.int.compare.eq", "scalar.int.compare.neq", "scalar.int.compare.lt", "scalar.int.compare.gt",
    "scalar.int.compare.lte", "scalar.int.compare.gte", "scalar.int.add", "scalar.int.sub", "scalar.int.mul",
    "scalar.bool.not", "scalar.bool.and", "scalar.bool.or",
}


def fast_path_is_pure(module: ir.Module, entry: str) -> bool:
    from hipy.cppbackend import _try_body_cannot_fail
    seen, todo = set(), [module.func(entry)]
    while todo:
        f = todo.pop()
        if f is None or id(f) in seen:
            continue
        seen.add(id(f))
        for op in _all_ops(f.body):
            match op:
                case ir.Constant() | ir.MakeRecord() | ir.RecordGet() | ir.Return() | ir.IfElse() | ir.Yield():
                    pass
                case ir.FunctionRef():
                    pass            # (followed where it is called, below)
                case ir.CallBuiltin(name="try_except"):
                    body, handler = op.args
                    todo.append(body.producer.func if isinstance(body.producer, ir.FunctionRef) else None)
                    if not _try_body_cannot_fail(body):
                        return False        # (its except may run: whatever it does, and the try itself)
                case ir.CallBuiltin() if op.name in _PURE:
                    pass
                case _:
                    return False
    return True


def output_layout(module: ir.Module, entry: str, shapes):
    """The fast path's result as pieces of its arguments and constants, or None. It is evaluated
    over the IR with each shaped argument's length (its shape's) known: Constant, substr with
    constant bounds (builtin.h's substr_view: start clamped to the length, the rest by
    string_view::substr), concatenate/concat_n, records, and a try/except whose body cannot fail."""
    from hipy.cppbackend import _try_body_cannot_fail

    def length(layout):
        return sum(len(p[1]) if p[0] == "lit" else p[3] - p[2] for p in layout)

    def substr(layout, start, end):
        n = length(layout)
        start = min(start, n)
        count = (end - start) if end >= start else n - start      # (size_t wrap: to the end)
        stop = min(start + count, n)
        out, pos = [], 0
        for p in layout:
            l = len(p[1]) if p[0] == "lit" else p[3] - p[2]
            a, b = max(start, pos), min(stop, pos + l)
            if a < b:
                out.append(("lit", p[1][a - pos:b - pos]) if p[0] == "lit" else ("arg", p[1], p[2] + a - pos, p[2] + b - pos))
            pos += l
        return out

    def run(fn, env):
        vals = dict(env)
        for op in fn.body.ops:
            match op:
                case ir.Constant(v=v) if isinstance(v, str) and not isinstance(v, bool):
                    vals[op.result] = [("lit", v.encode("utf-8"))] if v else []
                case ir.Constant(v=v) if isinstance(v, int) and not isinstance(v, bool):
                    vals[op.result] = v
                case ir.FunctionRef():
                    vals[op.result] = op
                case ir.MakeRecord():
                    vals[op.result] = {k: vals.get(v) for k, v in op.values.items()}
                case ir.RecordGet():
                    rec = vals.get(op.record)
                    if not isinstance(rec, dict) or rec.get(op.member) is None:
                        return None
                    vals[op.result] = rec[op.member]
                case ir.CallBuiltin(name="scalar.string.substr") if not (op.attributes or {}).get("cp"):
                    s_, a, b = (vals.get(x) for x in op.args)
                    if not isinstance(s_, list) or not isinstance(a, int) or not isinstance(b, int) or a < 0:
                        return None
                    vals[op.result] = substr(s_, a, b)
                case ir.CallBuiltin(name="scalar.string.concatenate" | "scalar.string.concat_n"):
                    parts = [vals.get(x) for x in op.args]
                    if not all(isinstance(x, list) for x in parts):
                        return None
                    vals[op.result] = [p for x in parts for p in x]
                case ir.CallBuiltin(name="try_except"):
                    body = op.args[0].producer
                    if not isinstance(body, ir.FunctionRef) or not _try_body_cannot_fail(op.args[0]):
                        return None
                    benv = {}
                    if body.closure is not None:
                        benv[body.func.args[-1]] = vals.get(body.closure)
                    r = run(body.func, benv)
                    if r is None:
                        return None
                    vals[op.result] = r
                case ir.Return():
                    return vals.get(op.values[0]) if len(op.values) == 1 else None
                case _:
                    return None
        return None

    fn = module.func(entry)
    env = {fn.args[i]: [("arg", i, 0, len(shape))] for i, shape in shapes.items()}
    r = run(fn, env)
    if not isinstance(r, list):
        return None
    # (adjacent pieces merged: one copy per run of the result)
    out = []
    for p in r:
        if out and p[0] == "lit" and out[-1][0] == "lit":
            out[-1] = ("lit", out[-1][1] + p[1])
        elif out and p[0] == "arg" and out[-1][0] == "arg" and out[-1][1] == p[1] and out[-1][3] == p[2]:
            out[-1] = ("arg", p[1], out[-1][2], p[3])
        else:
            out.append(p)
    return out
