# ---------------------------------------------------------------------
# Streaming producers: `for x in s.split(sep)` without the list.
#
# `s.split(sep)`, `s.split()` and `pattern.findall(s)` build a whole std::vector<std::string>
# -- one heap-allocated copy of every piece -- even when the only thing that ever reads that
# list is one for-loop (or comprehension) walking it front to back, typically to build another
# list, a set, a count or a joined string from it. This pass rewrites such a pair
#
#     %l = builtin scalar.string.split(%s, %sep, %maxsplit)
#     %r = builtin list.iter(%fn, %ro, %iv, %l)
#
# into one loop over the pieces as they are found,
#
#     %r = builtin scalar.string.split.iter(%fn, %ro, %iv, %s, %sep, %maxsplit)
#
# (likewise scalar.string.split_whitespace.iter, re.findall_group1.iter), which the backend
# lowers to builtin::string::split_for_each & co.: each piece is a std::string_view into `s`,
# handed to the loop body as it is found, and a loop that stops early (break, return) stops the
# splitting too. apply_views below then lets the loop body take that piece as a
# std::string_view parameter where view_analysis can prove the body only reads it, so a piece
# that is only looked at (`len(w) > 2`, `w in stopwords`, `w.lower()`) is never copied at all.
#
# Soundness: the list must have no other use (anywhere in the module), and producer and loop must
# sit in the same block with nothing between them that could fail or have an effect -- the split
# itself now runs where the loop runs. (Its one error, ValueError for an empty separator, is
# still raised before the loop body runs for the first time.)
# ---------------------------------------------------------------------
from hipy import ir
from hipy.opt import view_analysis
from hipy.opt.escape_analysis import _ModuleIndex
from hipy.opt.peepholes import is_pure

PRODUCERS = {
    "scalar.string.split": "scalar.string.split.iter",
    "scalar.string.split_whitespace": "scalar.string.split_whitespace.iter",
    "re.findall_group1": "re.findall_group1.iter",
    # heapq.nlargest(n, counts, key=counts.get) walked by a loop (frequentterms' join): the keys
    # in rank order, straight out of the dict
    "dict.top_n_keys_by_value": "dict.top_n_keys_by_value.iter",
    # itertools.combinations(pool, r) walked by a loop: each combination generated into one
    # reused buffer, handed to the loop body -- only when the body only reads it (_reads_only)
    "itertools.combinations": "itertools.combinations.iter",
}
# loop element -> the producer whose loop may hand out one reused buffer, only if read-only
_REUSED_ELEMENT = {"itertools.combinations"}
# (scalar.string.join_list: peepholes' fused sep.join(lst) / json.dumps(lst), which only reads lst)
_READ_ONLY_USES = {"list.iter": 3, "list.length": 0, "list.at": 0, "scalar.string.join_list": 2}


def _reads_only(loop, uses):
    """The loop function's element parameter is only read: iterated, measured, indexed (so a
    buffer reused for the next element is never seen again)."""
    ref = loop.args[0].producer
    if not isinstance(ref, ir.FunctionRef) or len(ref.func.args) < 3:
        return False
    elem = ref.func.args[2]
    for use in uses.get(elem, []):
        if not (isinstance(use, ir.CallBuiltin) and use.name in _READ_ONLY_USES):
            return False
        pos = [i for i, a in enumerate(use.args) if a is elem]
        if pos != [_READ_ONLY_USES[use.name]]:
            return False
    return True
# loop builtins taking (fn, ro, iv, <producer args...>); the loop function's element (args[2]) is
# a std::string_view into the producer's string while that function runs
STREAM_ITERS = frozenset(PRODUCERS.values())
# loops whose element can be handed to the loop function as a std::string_view: the streaming
# loops above, and loops over a parsed JSON document's strings (alive for the whole function:
# json.loads_handle never runs in a loop, see cppbackend), which cppbackend converts with
# json_as<std::string_view> / passes the key's view straight through
# sep.join(x for x in s.split(d) if pred(x)) as one loop appending to the result (fuse_filter_joins)
FILTER_JOINS = {"scalar.string.split.iter": "scalar.string.split.filter_join",
                "scalar.string.split_whitespace.iter": "scalar.string.split_whitespace.filter_join"}
_VIEW_ELEMENT_LOOPS = STREAM_ITERS | {"json.list_iter", "json.dict_iter_keys", "json.dict_iter_values"} \
    | set(FILTER_JOINS.values())


def _blocks(block):
    yield block
    for op in block.ops:
        for nested in op.get_nested_blocks():
            yield from _blocks(nested)


def _uses(module):
    uses = {}
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in block.ops:
                if op.get_nested_blocks():
                    continue    # (an IfElse lists its branches' uses too; they are counted there)
                for v in op.get_used_values():
                    uses.setdefault(v, []).append(op)
    return uses


def apply(module: ir.Module):
    uses = _uses(module)
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for loop in list(block.ops):
                if not (isinstance(loop, ir.CallBuiltin) and loop.name == "list.iter" and len(loop.args) == 4):
                    continue
                src = loop.args[3]
                producer = src.producer
                if not (isinstance(producer, ir.CallBuiltin) and producer.name in PRODUCERS
                        and producer.result is src and uses.get(src, []) == [loop]
                        and producer in block.ops):
                    continue
                if producer.name in _REUSED_ELEMENT and not _reads_only(loop, uses):
                    continue
                i, j = block.ops.index(producer), block.ops.index(loop)
                if i > j or not all(is_pure(op) for op in block.ops[i + 1:j]):
                    continue
                attributes = dict(producer.attributes or {})
                attributes.update(loop.attributes or {})
                loop.name = PRODUCERS[producer.name]
                loop.args = loop.args[:3] + list(producer.args)
                loop.attributes = attributes
                block.ops.remove(producer)
    return module


def hoist_json_escapes(module: ir.Module):
    """`for c in itertools.combinations(pool, r): ... json.dumps(list(c)) ...` (combinations):
    every combination's elements were JSON-escaped again for each combination they are in -- a
    name of a 10-author list 9 times for the pairs. When the loop function only hands its
    combination to the fused json.dumps (scalar.string.join_list {escaped}), the pool is escaped
    once, before the loop (list.json_escape_each: each element quoted and escaped), and the
    dumps becomes a plain join of the escaped strings. Escaping a str cannot fail, so escaping
    elements no combination uses (r > len(pool)) changes nothing."""
    uses = _uses(module)
    refcount = {}
    for fn in module.block.ops:
        if isinstance(fn, ir.Function):
            for block in _blocks(fn.body):
                for op in block.ops:
                    if isinstance(op, ir.FunctionRef):
                        refcount[op.func] = refcount.get(op.func, 0) + 1
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for loop in list(block.ops):
                if not (isinstance(loop, ir.CallBuiltin) and loop.name == "itertools.combinations.iter"):
                    continue
                ref = loop.args[0].producer
                if not isinstance(ref, ir.FunctionRef) or ref.closure is not None or refcount.get(ref.func) != 1 \
                        or len(ref.func.args) != 3:
                    continue
                comb = ref.func.args[2]
                joins = uses.get(comb, [])
                if not joins or not all(isinstance(u, ir.CallBuiltin) and u.name == "scalar.string.join_list"
                                        and (u.attributes or {}).get("escaped") and u.args[2] is comb
                                        and comb not in u.args[:2] for u in joins):
                    continue
                pool = loop.args[3]
                pt = pool.type
                if not (isinstance(pt, ir.ListType) and isinstance(pt.element_type, ir.StringType)):
                    continue
                # (unboxed: a function-local list -- only the loop reads it, and the loop function
                # only through its combination -- whose string buffers are recycled when it dies)
                esc_t = ir.ListType(ir.StringType(), boxed=False)
                esc = ir.CallBuiltin(ir.Block(), "list.json_escape_each", [pool], esc_t, side_effects=False)
                block.ops.insert(block.ops.index(loop), esc)
                loop.args[3] = esc.result
                ct = ir.ListType(ir.StringType(), boxed=comb.type.boxed if isinstance(comb.type, ir.ListType) else True)
                comb.type = ct
                ref.func.arg_types[2] = ct
                for u in joins:
                    u.attributes = dict(u.attributes, escaped=False)
    return module


def _resolve_through(v, param, ro_value):
    """The value `v` (inside a loop function whose read-only record parameter is `param`) stands
    for at the loop's call site, where that record is `ro_value`: a constant, or a chain of
    record_gets from `param` followed through the MakeRecords that built `ro_value`. None if
    neither."""
    p = v.producer
    if isinstance(p, ir.Constant):
        return ("const", p.v)
    path = []
    while isinstance(p, ir.RecordGet):
        path.append(p.member)
        if p.record is param:
            cur = ro_value
            for m in reversed(path):
                mk = cur.producer
                if not (isinstance(mk, ir.MakeRecord) and m in mk.values):
                    return None
                cur = mk.values[m]
            return ("value", cur)
        p = p.record.producer
    return None


def _filter_join_shape(loop_fn):
    """For a loop function (ro, acc, x) whose body is
        <ops not reading acc>; p = ...
        r = if p { acc.<a> + sep (unless acc.<f>) + x, f = False } else { acc }
        return r
    (the loop a list comprehension with a filter, joined, is traced to): (index of the if/else
    in the body, p, sep value inside the function, f, a), else None."""
    ro, acc, x = loop_fn.args
    body = loop_fn.body.ops
    if len(body) < 2 or not isinstance(body[-1], ir.Return) or len(body[-1].values) != 1:
        return None
    br = body[-2]
    if not (isinstance(br, ir.IfElse) and br.results and len(br.results) == 1 and body[-1].values[0] is br.results[0]):
        return None
    els = br.elseBody.ops
    if not (len(els) == 1 and isinstance(els[0], ir.Yield) and els[0].values == [acc]):
        return None
    ths = br.ifBody.ops
    if not (ths and isinstance(ths[-1], ir.Yield) and len(ths[-1].values) == 1):
        return None
    mk = ths[-1].values[0].producer
    if not (isinstance(mk, ir.MakeRecord) and len(mk.values) == 2):
        return None
    cat = None
    f = a = None
    for m, v in mk.values.items():
        if isinstance(v.producer, ir.Constant) and v.producer.v is False:
            f = m
        elif isinstance(v.producer, ir.CallBuiltin) and v.producer.name == "scalar.string.concatenate":
            a, cat = m, v.producer
    if f is None or cat is None or cat.args[1] is not x or cat.attributes:
        return None
    inner = cat.args[0].producer                  # if not acc.f: acc.a + sep else acc.a
    if not (isinstance(inner, ir.IfElse) and len(inner.results) == 1 and inner.results[0] is cat.args[0]):
        return None
    neg = inner.cond.producer
    if not (isinstance(neg, ir.CallBuiltin) and neg.name == "scalar.bool.not"):
        return None
    fget = neg.args[0].producer
    if not (isinstance(fget, ir.RecordGet) and fget.record is acc and fget.member == f):
        return None
    e_ops = inner.elseBody.ops
    if not (len(e_ops) == 1 and isinstance(e_ops[0], ir.Yield)):
        return None
    aget = e_ops[0].values[0].producer
    if not (isinstance(aget, ir.RecordGet) and aget.record is acc and aget.member == a):
        return None
    t_ops = inner.ifBody.ops
    if not (len(t_ops) == 2 and isinstance(t_ops[1], ir.Yield)):
        return None
    cat1 = t_ops[0]
    if not (isinstance(cat1, ir.CallBuiltin) and cat1.name == "scalar.string.concatenate" and not cat1.attributes
            and t_ops[1].values == [cat1.result] and cat1.args[0] is aget.result):
        return None
    sep = cat1.args[1]
    allowed = {fget, aget, neg, inner, cat, mk, ths[-1], f and mk.values[f].producer}
    sp = sep.producer
    if sp is not None and sp in ths:
        allowed.add(sp)
        q = sp
        while isinstance(q, ir.RecordGet) and q.record.producer in ths:   # (a chain of gets from ro)
            q = q.record.producer
            allowed.add(q)
    if set(ths) != allowed:
        return None
    # nothing before the if/else may read acc
    for op in _blocks_ops(body[:-2]):
        if acc in op.get_used_values():
            return None
    return len(body) - 2, br.cond, sep, f, a


def _blocks_ops(ops):
    for op in ops:
        yield op
        for nb in op.get_nested_blocks():
            yield from _blocks_ops(nb.ops)


def fuse_filter_joins(module: ir.Module):
    """sep.join([x for x in s.split(d) if pred(x)]) (filterstopwords, removeshortterms, clean): the
    streaming split loop (apply above) whose function only either keeps its accumulator or
    appends sep and x to it becomes scalar.string.split.filter_join -- one loop appending each
    kept piece to one output string, built in place. Before, the accumulator (a record of a flag
    and the growing string) went into the loop function and came back out by value for every
    piece: several string moves per piece, two concatenations per kept one. The loop function is
    cut down to the predicate (it returns pred(x); its accumulator parameter becomes an empty
    record, never read); args stay [fn, ro, iv, <the split's args>] plus the separator."""
    refcount = {}
    for fn in module.block.ops:
        if isinstance(fn, ir.Function):
            for block in _blocks(fn.body):
                for op in block.ops:
                    if isinstance(op, ir.FunctionRef):
                        refcount[op.func] = refcount.get(op.func, 0) + 1
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for loop in list(block.ops):
                if not (isinstance(loop, ir.CallBuiltin) and loop.name in FILTER_JOINS
                        and not (loop.attributes or {}).get("stop_unless")):
                    continue
                ref = loop.args[0].producer
                if not isinstance(ref, ir.FunctionRef) or ref.closure is not None or refcount.get(ref.func) != 1 \
                        or len(ref.func.args) != 3:
                    continue
                shape = _filter_join_shape(ref.func)
                if shape is None:
                    continue
                at, pred, sep_in, f, a = shape
                init = loop.args[2].producer
                if not (isinstance(init, ir.MakeRecord) and set(init.values) == {f, a}
                        and isinstance(init.values[f].producer, ir.Constant) and init.values[f].producer.v is True):
                    continue
                sep = _resolve_through(sep_in, ref.func.args[0], loop.args[1])
                if sep is None:
                    continue
                if sep[0] == "const":
                    if not isinstance(sep[1], str):
                        continue
                    c = ir.Constant(ir.Block(), sep[1], ir.string)
                    block.ops.insert(block.ops.index(loop), c)
                    sep_v = c.result
                else:
                    sep_v = sep[1]
                # the loop function becomes the predicate
                lf = ref.func
                ops = lf.body.ops
                del ops[at:]
                ops.append(ir.Return(ir.Block(), [pred]))
                lf.body.ops = ops
                lf.res_type = ir.bool
                empty = ir.RecordType([])
                lf.args[1].type = empty
                lf.arg_types[1] = empty
                ref.return_type = ir.FunctionRefType(lf, None)
                ref.result.type = ref.return_type
                loop.name = FILTER_JOINS[loop.name]
                loop.args = loop.args + [sep_v]
                loop.attributes = dict(loop.attributes or {}, first=f, acc=a)
    return module


# sep.join(k for k in s.split(d) if <k != '' and> <k | k[0].lower() + k[1:]> (not) in T) with a
# one-byte d: builtin::string::filter_join_lookup, the split and the lookups batched (batch_filter_joins)
FILTER_JOIN_LOOKUPS = {"scalar.string.split.filter_join": "scalar.string.split.filter_join_lookup"}
_PRED_OPS = {"scalar.string.compare.eq", "scalar.bool.not", "set.contains", "scalar.string.lower_first_concat",
             "scalar.string.char_length", "scalar.int.compare.gt", "scalar.int.compare.lt", "scalar.int.compare.gte",
             "scalar.int.compare.lte", "scalar.int.compare.eq", "scalar.int.compare.neq"}


def _eval_int(v, n, x):
    """The value of int `v` (inside a filter_join predicate) for a piece x of n characters, or None
    if it depends on anything else: constants, char_length(x), comparisons and if/else merges."""
    import operator
    p = v.producer
    if isinstance(p, ir.Constant):
        return p.v if isinstance(p.v, (int, bool)) else None
    if isinstance(p, ir.CallBuiltin):
        if p.name == "scalar.string.char_length" and p.args == [x]:
            return n
        cmp = {"scalar.int.compare.gt": operator.gt, "scalar.int.compare.lt": operator.lt,
               "scalar.int.compare.gte": operator.ge, "scalar.int.compare.lte": operator.le,
               "scalar.int.compare.eq": operator.eq, "scalar.int.compare.neq": operator.ne}.get(p.name)
        if cmp is not None and len(p.args) == 2:
            a, b = _eval_int(p.args[0], n, x), _eval_int(p.args[1], n, x)
            return None if a is None or b is None else cmp(a, b)
        return None
    if isinstance(p, ir.IfElse) and v in p.results:
        c = _eval_int(p.cond, n, x)
        if c is None:
            return None
        blk = p.ifBody if c else p.elseBody
        y = blk.ops[-1] if blk.ops else None
        if not isinstance(y, ir.Yield):
            return None
        return _eval_int(y.values[p.results.index(v)], n, x)
    return None


def _lookup_predicate(fn):
    """For a filter_join predicate (ro, (), x) -> bool of the shape
        [x != '' and] <key> (not) in T,   key = x | x[0].lower() + x[1:]
    : (T inside fn, negate, nonempty, lower_first), else None."""
    ro, _acc, x = fn.args
    body = fn.body.ops
    if not body or not isinstance(body[-1], ir.Return) or len(body[-1].values) != 1:
        return None
    for op in _blocks_ops(body):
        if isinstance(op, (ir.Constant, ir.IfElse, ir.Yield, ir.Return, ir.RecordGet)):
            continue
        if isinstance(op, ir.CallBuiltin) and op.name in _PRED_OPS:
            continue
        return None
    r = body[-1].values[0]
    nonempty = False
    p = r.producer
    if isinstance(p, ir.IfElse) and len(p.results) == 1:
        cond = p.cond.producer
        eq = cond.args[0].producer if isinstance(cond, ir.CallBuiltin) and cond.name == "scalar.bool.not" else None
        if not (isinstance(eq, ir.CallBuiltin) and eq.name == "scalar.string.compare.eq" and len(eq.args) == 2
                and x in eq.args and any(isinstance(a.producer, ir.Constant) and a.producer.v == "" for a in eq.args)):
            return None
        e = p.elseBody.ops
        if not (len(e) == 1 and isinstance(e[0], ir.Yield) and e[0].values == [p.cond]):
            return None
        t = p.ifBody.ops
        if not (t and isinstance(t[-1], ir.Yield)):
            return None
        r = t[-1].values[0]
        nonempty = True
    p = r.producer
    negate = False
    if isinstance(p, ir.CallBuiltin) and p.name == "scalar.bool.not":
        negate, r = True, p.args[0]
        p = r.producer
    if not (isinstance(p, ir.CallBuiltin) and p.name == "set.contains" and len(p.args) == 2):
        return None
    table, key = p.args
    if key is x:
        lower_first = False
    else:
        k = key.producer
        if not (nonempty and isinstance(k, ir.CallBuiltin) and k.name == "scalar.string.lower_first_concat"
                and k.args[0] is x):
            return None
        # key = x[0].lower() + x[a:b]: a == 1 and b == len(x) for every non-empty x (x[1:]),
        # checked by evaluating the bounds' code
        for n in range(1, 81):
            if _eval_int(k.args[1], n, x) != 1 or _eval_int(k.args[2], n, x) != n:
                return None
        lower_first = True
    return table, negate, nonempty, lower_first


def batch_filter_joins(module: ir.Module):
    """sep.join(k for k in s.split(d) if k != '' and k[0].lower() + k[1:] not in STOP) and the like
    (filterstopwords): a filter_join (fuse_filter_joins) whose predicate is only a lookup of the
    piece, or of k[0].lower() + k[1:], in a constant set -- optionally after k != '' -- becomes
    scalar.string.split.filter_join_lookup, which cppbackend lowers to builtin::string::
    filter_join_lookup: the pieces found by SIMD, their lookups made 8 at a time (the hot tier and
    Bloom filter structure_specialization builds for the set), the output written without a
    branch per piece. The separator must be one constant byte and maxsplit -1. args = [s, d,
    maxsplit, sep, prefix, T]; the result is the same record the filter_join returned."""
    import copy
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for loop in list(block.ops):
                if not (isinstance(loop, ir.CallBuiltin) and loop.name in FILTER_JOIN_LOOKUPS):
                    continue
                ref = loop.args[0].producer
                if not isinstance(ref, ir.FunctionRef) or ref.closure is not None:
                    continue
                s_v, d_v, max_v, sep_v = loop.args[3], loop.args[4], loop.args[5], loop.args[-1]
                d = d_v.producer
                if not (isinstance(d, ir.Constant) and isinstance(d.v, str) and len(d.v.encode()) == 1):
                    continue
                if not (isinstance(max_v.producer, ir.Constant) and max_v.producer.v == -1):
                    continue
                found = _lookup_predicate(ref.func)
                if found is None:
                    continue
                table_in, negate, nonempty, lower_first = found
                tp = table_in.producer
                if isinstance(tp, ir.Constant):
                    c = ir.Constant(ir.Block(), tp.v, copy.copy(tp.result.type))
                    block.ops.insert(block.ops.index(loop), c)
                    table_v = c.result
                else:
                    res = _resolve_through(table_in, ref.func.args[0], loop.args[1])
                    if res is None or res[0] != "value":
                        continue
                    table_v = res[1]
                init = loop.args[2].producer
                a_m = loop.attributes["acc"]
                loop.name = FILTER_JOIN_LOOKUPS[loop.name]
                loop.args = [s_v, d_v, max_v, sep_v, init.values[a_m], table_v]
                loop.attributes = dict(loop.attributes, negate=negate, nonempty=nonempty, lower_first=lower_first)
    return module


def _reaches(record, value):
    """`value` is (a member of a member of ...) the record `record` is built from."""
    p = record.producer
    if record is value:
        return True
    if isinstance(p, ir.MakeRecord):
        return any(_reaches(v, value) for v in p.values.values())
    return not isinstance(p, ir.Constant) and isinstance(record.type, ir.RecordType)  # (unknown: assume so)


def apply_views(module: ir.Module):
    """Retypes the element parameter of a streaming (or JSON) loop's function to StringType(view=True)
    when view_analysis proves the function only reads it (or yields it into a merge that is
    itself only read). Run after view_analysis.apply_view_specialization: it reuses the same
    soundness check (_is_view_safe), and only changes the parameter's type -- the piece it views
    lives in the producer's string, which is alive (and unchanged) for as long as the loop runs."""
    idx = _ModuleIndex.build(module)
    yield_owners = view_analysis._build_yield_owners(module)
    memo = {}
    refcount = {}
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in block.ops:
                if isinstance(op, ir.FunctionRef):
                    refcount[op.func] = refcount.get(op.func, 0) + 1
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in block.ops:
                if not (isinstance(op, ir.CallBuiltin) and op.name in _VIEW_ELEMENT_LOOPS):
                    continue
                ref = op.args[0].producer
                if not isinstance(ref, ir.FunctionRef) or ref.closure is not None or refcount.get(ref.func) != 1:
                    continue
                loop_fn = ref.func
                if len(loop_fn.args) != 3 or not isinstance(loop_fn.args[2].type, ir.StringType):
                    continue
                elem = loop_fn.args[2]
                if op.name == "dict.top_n_keys_by_value.iter" and _reaches(op.args[1], op.args[3]):
                    # a view of a key would dangle if the loop body inserted into that dict
                    continue
                if view_analysis._is_view_safe(elem, idx, yield_owners, set(), memo):
                    t = ir.StringType(view=True)
                    elem.type = t
                    loop_fn.arg_types[2] = t
    return module
