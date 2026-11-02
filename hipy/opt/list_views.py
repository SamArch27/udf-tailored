# ---------------------------------------------------------------------
# Lists of std::string_view: s.split(...) whose pieces are only read.
#
# `sorted(name.split(' '))`, `" ".join(sorted(x.split()))`, `len(s.split(','))`: the list is
# built, read and dropped while `s` is still alive and unchanged, yet every piece is copied into
# its own std::string. This pass gives such a split a list of std::string_view into `s` instead
# (builtin::string::split_into fills either), when
#
#   * the list never escapes its function: unboxed (escape_analysis), and every use of it is
#     list.sort with the default `<` comparator, list.length, list.at whose result is
#     view-safe (view_analysis._is_view_safe), scalar.string.join_list (peepholes' fused
#     sep.join / json.dumps, which only reads it), or list.iter whose loop function only reads
#     its element (view-safe) -- nothing appends to, stores, returns or packs the list;
#   * `s` outlives it: `s` is pinned against move-on-last-use for the rest of its function (as
#     view_analysis does for a substring's source), and nothing can modify a str.
#
# Also: the entry function returning `s.split(...)` of one of its own string parameters, directly
# or as a field of the returned tuple (UDFBench's strsplitv): the pieces are views into the
# argument, which the caller -- the DuckDB wrapper (cppbackend's generate_duckdb_wrapper) --
# keeps alive and unchanged until it has written the result into DuckDB's vector, right after
# the call. One copy (into DuckDB) instead of two.
#
# Purely retyping (the list's element type, a loop function's element parameter, a list.at
# result, a returned record) plus the pin, like view_analysis. Runs right after view_analysis.
# ---------------------------------------------------------------------
from hipy import ir
from hipy.opt.escape_analysis import _all_ops, _ModuleIndex
from hipy.opt import view_analysis as va

_SPLITS = {"scalar.string.split", "scalar.string.split_whitespace"}
# Set by a caller that keeps the entry function's string arguments alive until it is done with
# the result (the DuckDB extension build, benchmarking/UDFBench/extension/build_extension.py):
# only then may a returned list view them. Off by default (e.g. a Python module wrapper converts
# the result after its argument temporaries are gone).
ENTRY_ARGS_OUTLIVE_RESULT = False


def _default_less(fn_ref: ir.SSAValue) -> bool:
    """The comparator is `a < b` on the two parameters (sorted()'s default)."""
    ref = fn_ref.producer
    if not isinstance(ref, ir.FunctionRef) or ref.closure is not None:
        return False
    fn = ref.func
    ops = fn.body.ops
    if len(fn.args) != 2 or len(ops) != 2 or not isinstance(ops[1], ir.Return):
        return False
    lt = ops[0]
    return (isinstance(lt, ir.CallBuiltin) and lt.name == "scalar.string.compare.lt"
            and lt.args == [fn.args[0], fn.args[1]] and ops[1].values == [lt.result])


def _element_reads_only(loop: ir.CallBuiltin, idx, owners, memo, refcount):
    """(loop function, its element parameter) for list.iter, if the function is this loop's
    alone and only reads its element (else None)."""
    ref = loop.args[0].producer
    if not isinstance(ref, ir.FunctionRef) or ref.closure is not None or len(ref.func.args) != 3 \
            or refcount.get(ref.func) != 1:
        return None
    elem = ref.func.args[2]
    return (ref.func, elem) if va._is_view_safe(elem, idx, owners, set(), memo) else None


def _returned_split_views(module: ir.Module, entry: str, idx):
    fn = next((f for f in module.block.ops if isinstance(f, ir.Function) and f.name == entry), None)
    if fn is None:
        return
    top = fn.body.ops
    for op in top:
        if not (isinstance(op, ir.CallBuiltin) and op.name in _SPLITS and op.args[0] in fn.args):
            continue
        t = op.result.type
        if not (isinstance(t, ir.ListType) and isinstance(t.element_type, ir.StringType) and not t.element_type.view):
            continue
        uses = [u for u in idx.uses_by_value.get(op.result, []) if not isinstance(u, ir.IfElse)]
        if len(uses) != 1 or uses[0] not in top:
            continue
        u = uses[0]
        new_list = ir.ListType(ir.StringType(view=True), boxed=t.boxed)
        if isinstance(u, ir.Return) and u.values == [op.result]:
            op.result.type = new_list
            fn.res_type = new_list
        elif isinstance(u, ir.MakeRecord) and list(u.values.values()).count(op.result) == 1:
            rets = [r for r in idx.uses_by_value.get(u.result, []) if not isinstance(r, ir.IfElse)]
            if not (len(rets) == 1 and isinstance(rets[0], ir.Return) and rets[0] in top
                    and rets[0].values == [u.result]):
                continue
            member = next(k for k, v in u.values.items() if v is op.result)
            rt = ir.RecordType([(m, new_list if m == member else mt) for m, mt in u.res_type.members])
            op.result.type = new_list
            u.res_type = rt
            u.result.type = rt
            fn.res_type = rt
        else:
            continue
        op.args[0].pinned_by_view = True


def apply(module: ir.Module, entry: str = None):
    idx = _ModuleIndex.build(module)
    if entry is not None and ENTRY_ARGS_OUTLIVE_RESULT:
        _returned_split_views(module, entry, idx)
    owners = va._build_yield_owners(module)
    memo = {}
    refcount = {}
    for fn in module.block.ops:
        if isinstance(fn, ir.Function):
            for o in _all_ops(fn.body):
                if isinstance(o, ir.FunctionRef):
                    refcount[o.func] = refcount.get(o.func, 0) + 1
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for op in _all_ops(fn.body):
            if not (isinstance(op, ir.CallBuiltin) and op.name in _SPLITS):
                continue
            t = op.result.type
            if not (isinstance(t, ir.ListType) and not t.boxed and isinstance(t.element_type, ir.StringType)
                    and not t.element_type.view):
                continue
            retype = []         # (value, new type) applied only if every use qualifies
            ok = True
            for use in idx.uses_by_value.get(op.result, []):
                if isinstance(use, ir.IfElse):
                    continue        # (the flattened uses of its branches, checked on their own)
                if not isinstance(use, ir.CallBuiltin):
                    ok = False
                    break
                pos = [i for i, a in enumerate(use.args) if a is op.result]
                if use.name == "list.sort" and pos == [0] and _default_less(use.args[1]):
                    continue
                if use.name == "list.length" and pos == [0]:
                    continue
                if use.name == "scalar.string.join_list" and pos == [2]:
                    continue
                if use.name == "list.at" and pos == [0] and isinstance(use.result.type, ir.StringType) \
                        and va._is_view_safe(use.result, idx, owners, set(), memo):
                    retype.append((use.result, ir.StringType(view=True)))
                    continue
                if use.name == "list.iter" and pos == [3] and not (use.attributes or {}).get("stop_unless"):
                    found = _element_reads_only(use, idx, owners, memo, refcount)
                    if found is not None and isinstance(found[1].type, ir.StringType):
                        retype.append((found, ir.StringType(view=True)))
                        continue
                ok = False
                break
            if not ok:
                continue
            op.result.type = ir.ListType(ir.StringType(view=True), boxed=False)
            for v, nt in retype:
                if isinstance(v, tuple):        # (a loop function's element parameter)
                    loop_fn, elem = v
                    elem.type = nt
                    loop_fn.arg_types[2] = nt
                else:
                    v.type = nt
            op.args[0].pinned_by_view = True
    return module
