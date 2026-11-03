# ---------------------------------------------------------------------
# Peepholes: a few local rewrites that avoid building a value only to take one piece of it, or
# looking the same key up three times.
#
#   s.split(sep)[k], re.findall(p, s)[k]     (k a constant >= 0, the list used nowhere else)
#       -> scalar.string.split.nth / scalar.string.split_whitespace.nth / re.findall_group1.nth:
#          scans only as far as the k-th piece and copies just that one, instead of building
#          the whole list. Out of range raises IndexError exactly as before.
#
#   acc + json.dumps_str_escape(x)           (the escaped string used nowhere else)
#       -> scalar.string.concatenate_json_escaped(acc, x): escapes `x` straight onto the end of
#          `acc` (the shape json.dumps(list) is traced to, see hipy/lib/json.py) instead of into
#          a temporary that is then appended.
#
#   s[i] == "c", s[i] != "c"                 (a one-character constant, s[i] used nowhere else)
#       -> scalar.string.at_eq: compares one char in place, with the same bounds check, instead
#          of building a one-character string.
#
#   if k in d: d[k] = d[k] + a               (collections.Counter, the classic counting loop;
#   else:      d[k] = b                       a, b int constants, d[k] used nowhere else)
#       -> dict.count_add(d, k, a, b): one hash lookup (try_emplace) instead of three
#          (contains, find, operator[]).
#
#   len(a & b), len(a | b)                   (the new set used nowhere else)
#       -> set.intersect_size / set.union_size: counts, without building the set (jaccard).
#
#   0 > len(s) (any constant <= 0; a slice's start bound, see _slice_bound in hipy/lib/builtins.py)
#       -> False, and an if/else on a constant condition becomes the branch it takes: `s[:k]`
#          no longer tests and merges its start bound on every call.
#
#   sep.join(lst), json.dumps(lst)           (lst a list of str: the loop hipy/lib/builtins.py's
#                                             join and hipy/lib/json.py's dumps are traced to)
#       -> scalar.string.join_list(prefix, sep, lst): the result sized once and filled (for
#          json.dumps, each element escaped onto it), instead of a loop whose body takes and
#          returns the growing string as a record field on every element.
#
#   s[0].lower() + s[a:b]                    (the key only looked up: set/dict membership, dict.get)
#       -> scalar.string.lower_first_concat(s, a, b), a std::string_view: s's own bytes when its
#          first character is ASCII and not a capital and a is 1 (filterstopwords' key -- nearly
#          every word), else built in a buffer local to the call site. No copy of the word, no
#          one-character string, no concatenation.
#
#   a + b + c + ...                          (each partial sum used nowhere else)
#       -> scalar.string.concat_n(a, b, c, ...): the result sized once and filled, instead of
#          one new string per `+` (cleandate's `y + "/" + m + "/" + d`).
#
# Runs after inlining (so a helper's code meets its caller's), before stream_producers.
# ---------------------------------------------------------------------
from hipy import ir

_NTH = {
    "scalar.string.split": "scalar.string.split.nth",
    "scalar.string.split_whitespace": "scalar.string.split_whitespace.nth",
    "re.findall_group1": "re.findall_group1.nth",
}
_PURE_BETWEEN = (ir.FunctionRef, ir.MakeRecord, ir.RecordGet, ir.Constant, ir.Undef)
# builtins that cannot fail and have no effect anyone else could observe: creating an empty
# container
_PURE_BUILTINS = {"dict.create", "list.create", "set.create"}


def is_pure(op) -> bool:
    """`op` neither fails nor has an effect: moving another op across it changes nothing."""
    if isinstance(op, _PURE_BETWEEN):
        return True
    return isinstance(op, ir.CallBuiltin) and op.name in _PURE_BUILTINS and not op.args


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


def _const(v):
    p = v.producer
    return p.v if isinstance(p, ir.Constant) else None


def _only_pure_between(block, first, last):
    i, j = block.ops.index(first), block.ops.index(last)
    return i < j and all(is_pure(op) for op in block.ops[i + 1:j])


def _replace(block, old, new_name, args, attributes=None):
    """Turns `old` (in place, keeping its result value) into builtin `new_name`(args)."""
    old.name = new_name
    old.args = list(args)
    old.attributes = attributes


def _count_add(ifelse, uses):
    """(d, k, a, b) if `ifelse` is `if k in d: d[k] = d[k] + a else: d[k] = b` (see above)."""
    if ifelse.results:
        return None
    cond = ifelse.cond.producer
    if not (isinstance(cond, ir.CallBuiltin) and cond.name == "dict.contains" and uses.get(ifelse.cond, []) == []):
        return None
    d, k = cond.args
    then_ops, else_ops = ifelse.ifBody.ops, ifelse.elseBody.ops
    if len(then_ops) != 5 or len(else_ops) != 3:
        return None
    get, a, add, set1, y1 = then_ops
    b, set2, y2 = else_ops
    ok = (isinstance(get, ir.CallBuiltin) and get.name == "dict.get" and get.args == [d, k]
          and isinstance(a, ir.Constant) and type(a.v) is int
          and isinstance(add, ir.CallBuiltin) and add.name == "scalar.int.add"
          and sorted(map(id, add.args)) == sorted([id(get.result), id(a.result)])
          and isinstance(set1, ir.CallBuiltin) and set1.name == "dict.set" and set1.args == [d, k, add.result]
          and isinstance(y1, ir.Yield) and not y1.values
          and isinstance(b, ir.Constant) and type(b.v) is int
          and isinstance(set2, ir.CallBuiltin) and set2.name == "dict.set" and set2.args == [d, k, b.result]
          and isinstance(y2, ir.Yield) and not y2.values
          and isinstance(getattr(d.type, "val_type", None), ir.IntType)
          and all(uses.get(v, []) == [u] for v, u in ((get.result, add), (add.result, set1), (a.result, add),
                                                    (b.result, set2))))
    return (d, k, a.v, b.v) if ok else None


_LENGTHS = {"scalar.string.length", "scalar.string.char_length", "list.length", "dict.length", "set.length"}


def _fold_length_compares(fn):
    """`c > n` / `n < c` with c a constant <= 0 and n a length: False."""
    for block in _blocks(fn.body):
        for op in list(block.ops):
            if not (isinstance(op, ir.CallBuiltin) and op.name in ("scalar.int.compare.gt", "scalar.int.compare.lt")
                    and len(op.args) == 2):
                continue
            c, n = op.args if op.name.endswith(".gt") else reversed(op.args)
            cv = _const(c)
            if (type(cv) is int and cv <= 0 and isinstance(n.producer, ir.CallBuiltin)
                    and n.producer.name in _LENGTHS):
                folded = ir.Constant(ir.Block(), False, op.result.type)
                folded.result = op.result
                op.result.producer = folded
                block.ops[block.ops.index(op)] = folded


def _inline_constant_ifelses(fn):
    """An if/else whose condition is a constant is replaced by the ops of the branch it takes."""
    changed = True
    while changed:
        changed = False
        for block in _blocks(fn.body):
            for op in block.ops:
                if not isinstance(op, ir.IfElse) or type(_const(op.cond)) is not bool:
                    continue
                body = op.ifBody if _const(op.cond) else op.elseBody
                if not body.ops or not isinstance(body.ops[-1], ir.Yield):
                    continue
                yielded = body.ops[-1].values
                i = block.ops.index(op)
                block.ops[i:i + 1] = body.ops[:-1]
                for result, value in zip(op.results, yielded):
                    for other in fn.body.ops:
                        other.replace_uses(result, value)
                changed = True
                break
            if changed:
                break


def apply(module: ir.Module):
    for fn in module.block.ops:
        if isinstance(fn, ir.Function):
            _fold_length_compares(fn)
            _inline_constant_ifelses(fn)
    uses = _uses(module)
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in list(block.ops):
                if isinstance(op, ir.IfElse):
                    m = _count_add(op, uses)
                    cond = op.cond.producer
                    if m is not None and cond in block.ops and _only_pure_between(block, cond, op):
                        d, k, a, b = m
                        new = ir.CallBuiltin(ir.Block(), "dict.count_add", [d, k], ir.void, attributes={"add": a, "init": b})
                        block.ops[block.ops.index(op)] = new
                        block.ops.remove(cond)
                    continue
                if not isinstance(op, ir.CallBuiltin):
                    continue
                if op.name == "list.at" and len(op.args) == 2:
                    lst, k = op.args
                    p = lst.producer
                    kv = _const(k)
                    if (isinstance(p, ir.CallBuiltin) and p.name in _NTH and p.result is lst
                            and type(kv) is int and kv >= 0 and uses.get(lst, []) == [op]
                            and p in block.ops and _only_pure_between(block, p, op)
                            and isinstance(op.result.type, ir.StringType)):
                        _replace(block, op, _NTH[p.name], list(p.args) + [k], dict(p.attributes or {}))
                        block.ops.remove(p)
                elif op.name == "set.length" and len(op.args) == 1:
                    x = op.args[0]
                    p = x.producer
                    if (isinstance(p, ir.CallBuiltin) and p.name in ("set.intersect", "set.union") and p.result is x
                            and len(p.args) == 2 and uses.get(x, []) == [op] and p in block.ops
                            and _only_pure_between(block, p, op)):
                        _replace(block, op, p.name + "_size", list(p.args))
                        block.ops.remove(p)
                elif op.name == "scalar.string.concatenate" and len(op.args) == 2:
                    a, e = op.args
                    p = e.producer
                    if (isinstance(p, ir.CallBuiltin) and p.name == "json.dumps_str_escape" and p.result is e
                            and uses.get(e, []) == [op] and p in block.ops and _only_pure_between(block, p, op)):
                        _replace(block, op, "scalar.string.concatenate_json_escaped", [a, p.args[0]])
                        block.ops.remove(p)
                elif op.name in ("scalar.string.compare.eq", "scalar.string.compare.neq") and len(op.args) == 2:
                    for at_pos in (0, 1):
                        ch_v, at_v = op.args[1 - at_pos], op.args[at_pos]
                        p = at_v.producer
                        c = _const(ch_v)
                        if (isinstance(p, ir.CallBuiltin) and p.name == "scalar.string.at" and p.result is at_v
                                and isinstance(at_v.type, ir.StringType)
                                and isinstance(c, str) and len(c) == 1 and ord(c) < 128
                                and uses.get(at_v, []) == [op] and p in block.ops
                                and _only_pure_between(block, p, op)):
                            _replace(block, op, "scalar.string.at_eq", list(p.args),
                                     {"char": c, "negate": op.name.endswith(".neq"),
                                      "cp": bool((p.attributes or {}).get("cp"))})
                            block.ops.remove(p)
                            break
    _fuse_lower_first(module, uses)
    _fuse_join_loops(module, uses)
    _fuse_concat_chains(module, uses)
    return module


# key uses lower_first_concat's view may have: lookups that only read the key (see view_analysis)
_KEY_ONLY_READ = {"set.contains": 1, "dict.contains": 1, "dict.get": 1}
# what may sit between s[0] and the concatenation (s[a:b]'s bounds): nothing that fails or acts
_BOUNDS_OPS = {"scalar.string.char_length", "scalar.string.lower", "scalar.string.substr",
               "scalar.int.compare.gt", "scalar.int.compare.lt", "scalar.int.compare.gte",
               "scalar.int.compare.lte", "scalar.int.compare.eq", "scalar.int.compare.neq"}


def _quiet(op):
    if isinstance(op, ir.Constant):
        return True
    if isinstance(op, ir.CallBuiltin):
        return op.name in _BOUNDS_OPS
    if isinstance(op, ir.IfElse):
        return all(isinstance(o, (ir.Yield, ir.Constant)) for b in op.get_nested_blocks() for o in b.ops)
    return False


def _fuse_lower_first(module, uses):
    """s[0].lower() + s[a:b] -> scalar.string.lower_first_concat(s, a, b) (see above). s[0] raises
    IndexError for an empty s; so does lower_first_concat, and everything between them (the slice's
    bounds) can neither fail nor act, so the error is the same."""
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in list(block.ops):
                if not (isinstance(op, ir.CallBuiltin) and op.name == "scalar.string.concatenate"
                        and len(op.args) == 2 and not op.attributes):
                    continue
                lo_v, sub_v = op.args
                low, sub = lo_v.producer, sub_v.producer
                if not (isinstance(low, ir.CallBuiltin) and low.name == "scalar.string.lower" and len(low.args) == 1
                        and isinstance(sub, ir.CallBuiltin) and sub.name == "scalar.string.substr"
                        and (sub.attributes or {}).get("cp") and len(sub.args) == 3):
                    continue
                at = low.args[0].producer
                if not (isinstance(at, ir.CallBuiltin) and at.name == "scalar.string.at" and len(at.args) == 2
                        and (at.attributes or {}).get("cp") and _const(at.args[1]) == 0):
                    continue
                s_v = at.args[0]
                if sub.args[0] is not s_v:
                    continue
                if not (uses.get(at.result, []) == [low] and uses.get(low.result, []) == [op]
                        and uses.get(sub.result, []) == [op]):
                    continue
                key_uses = uses.get(op.result, [])
                if not key_uses or not all(isinstance(u, ir.CallBuiltin) and u.name in _KEY_ONLY_READ
                                           and [i for i, a in enumerate(u.args) if a is op.result] == [_KEY_ONLY_READ[u.name]]
                                           for u in key_uses):
                    continue
                if not all(x in block.ops for x in (at, low, sub)):
                    continue
                i, j = block.ops.index(at), block.ops.index(op)
                if not all(_quiet(o) for o in block.ops[i + 1:j]):
                    continue
                _replace(block, op, "scalar.string.lower_first_concat", [s_v, sub.args[1], sub.args[2]])
                op.result.type = ir.StringType(view=True)
                op.ret_type = op.result.type
                s_v.pinned_by_view = True
                for dead in (sub, low, at):
                    block.ops.remove(dead)
                for v in (s_v, sub.args[1], sub.args[2]):
                    uses.setdefault(v, []).append(op)


def _join_loop(op, uses):
    """(prefix, sep, lst, escaped, result RecordGet) if `op` is a list.iter of the join shape:

        acc, first = prefix, True
        for v in lst:
            if not first: acc = acc + sep
            first = False
            acc = acc + v                 (or acc + json.dumps(v): escaped)

    with only `acc` read afterwards (by one RecordGet). None otherwise."""
    if not (isinstance(op, ir.CallBuiltin) and op.name == "list.iter" and len(op.args) == 4
            and not (op.attributes or {}).get("stop_unless")):
        return None
    ref, init = op.args[0].producer, op.args[2].producer
    if not (isinstance(ref, ir.FunctionRef) and ref.closure is None and isinstance(init, ir.MakeRecord)):
        return None
    fn = ref.func
    if len(fn.args) != 3:
        return None
    ro_p, st_p, el_p = fn.args
    body = fn.body.ops
    if not body or not isinstance(body[-1], ir.Return) or len(body[-1].values) != 1:
        return None
    mk = body[-1].values[0].producer
    if not isinstance(mk, ir.MakeRecord) or len(mk.values) != 2 or mk not in body:
        return None
    flag = [k for k, v in mk.values.items() if isinstance(v.producer, ir.Constant) and v.producer.v is False]
    if len(flag) != 1:
        return None
    f = flag[0]
    a = next(k for k in mk.values if k != f)
    x = mk.values[a].producer
    if not (isinstance(x, ir.CallBuiltin) and not x.attributes and x.args[1] is el_p
            and x.name in ("scalar.string.concatenate", "scalar.string.concatenate_json_escaped")):
        return None
    ifop = x.args[0].producer
    if not (isinstance(ifop, ir.IfElse) and len(ifop.results) == 1 and x.args[0] is ifop.results[0]):
        return None
    neg = ifop.cond.producer
    if not (isinstance(neg, ir.CallBuiltin) and neg.name == "scalar.bool.not"):
        return None
    flag_get = neg.args[0].producer
    if not (isinstance(flag_get, ir.RecordGet) and flag_get.record is st_p and flag_get.member == f):
        return None
    els = ifop.elseBody.ops
    if not (len(els) == 1 and isinstance(els[0], ir.Yield) and len(els[0].values) == 1):
        return None
    acc_get = els[0].values[0].producer
    if not (isinstance(acc_get, ir.RecordGet) and acc_get.record is st_p and acc_get.member == a):
        return None
    ths = ifop.ifBody.ops
    if not (ths and isinstance(ths[-1], ir.Yield) and len(ths[-1].values) == 1):
        return None
    cat = ths[-1].values[0].producer
    if not (isinstance(cat, ir.CallBuiltin) and cat.name == "scalar.string.concatenate" and not cat.attributes
            and cat.args[0] is acc_get.result):
        return None
    sep_p = cat.args[1].producer
    allowed_then = {cat, ths[-1]}
    allowed_body = {acc_get, flag_get, neg, ifop, x, mk.values[f].producer, mk, body[-1]}
    if isinstance(sep_p, ir.Constant) and isinstance(sep_p.v, str):
        sep = ("const", sep_p.v)
        (allowed_then if sep_p in ths else allowed_body).add(sep_p)
    elif isinstance(sep_p, ir.RecordGet) and sep_p.record is ro_p:
        ro = op.args[1].producer
        if not (isinstance(ro, ir.MakeRecord) and sep_p.member in ro.values):
            return None
        sep = ("value", ro.values[sep_p.member])
        allowed_body.add(sep_p)
    else:
        return None
    if set(ths) != allowed_then or set(body) != allowed_body:
        return None
    first = init.values.get(f)
    if not (first is not None and isinstance(first.producer, ir.Constant) and first.producer.v is True
            and a in init.values):
        return None
    lt = op.args[3].type
    if not (isinstance(lt, ir.ListType) and isinstance(lt.element_type, ir.StringType)):
        return None
    users = uses.get(op.result, [])
    if not (len(users) == 1 and isinstance(users[0], ir.RecordGet) and users[0].member == a):
        return None
    return init.values[a], sep, op.args[3], x.name.endswith("json_escaped"), users[0]


def _fuse_join_loops(module, uses):
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in list(block.ops):
                m = _join_loop(op, uses)
                if m is None:
                    continue
                prefix, sep, lst, escaped, rg = m
                if rg not in block.ops or not _only_pure_between(block, op, rg):
                    continue
                i = block.ops.index(op)
                if sep[0] == "const":
                    c = ir.Constant(ir.Block(), sep[1], ir.string)
                    block.ops.insert(i, c)
                    sep_v = c.result
                else:
                    sep_v = sep[1]
                new = ir.CallBuiltin(ir.Block(), "scalar.string.join_list", [prefix, sep_v, lst], rg.result.type,
                                     attributes={"escaped": escaped})
                new.result = rg.result
                rg.result.producer = new
                block.ops[block.ops.index(rg)] = new
                block.ops.remove(op)
                for v in (prefix, sep_v, lst):
                    uses.setdefault(v, []).append(new)


_CONCATS = ("scalar.string.concatenate", "scalar.string.concat_n")


def _fuse_concat_chains(module, uses):
    """(a + b) + c -> concat_n(a, b, c), and on along the chain, where every partial sum is used
    only by the next `+` of the same block. Concatenation cannot fail, so the partial sums can be
    folded into the last one wherever they stand in the block."""
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        for block in _blocks(fn.body):
            for op in list(block.ops):
                if not (isinstance(op, ir.CallBuiltin) and op.name in _CONCATS and not op.attributes):
                    continue
                args, merged = [], False
                for v in op.args:
                    p = v.producer
                    if (isinstance(p, ir.CallBuiltin) and p.name in _CONCATS and not p.attributes
                            and p.result is v and uses.get(v, []) == [op] and p in block.ops):
                        args.extend(p.args)
                        for a in p.args:
                            uses[a] = [op if u is p else u for u in uses.get(a, [])]
                        block.ops.remove(p)
                        merged = True
                    else:
                        args.append(v)
                if merged:
                    _replace(block, op, "scalar.string.concat_n", args)
