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
_VIEW_ELEMENT_LOOPS = STREAM_ITERS | {"json.list_iter", "json.dict_iter_keys", "json.dict_iter_values"}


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
