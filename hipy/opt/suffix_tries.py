# ---------------------------------------------------------------------
# Structure specialization for constant suffix lists: one reversed trie instead of many endswith.
#
# Code like the Porter stemmer tests one word against long lists of constant suffixes --
# `for suffix in ('ed', 'edly', 'ing', 'ingly'): if word.endswith(suffix): ...`, the 24
# (suffix, replacement, condition) triples of step 2, chains of `if word.endswith('sses') ...
# elif ...`. Tracing unrolls each loop over a constant tuple, so a function ends up with dozens of
# scalar.string.endswith(word, <constant>) on the same `word`, each one comparing from the end
# again.
#
# This pass groups, per function, the endswith tests of one string value against constants. A
# group of at least MIN_GROUP different suffixes (at most 64) becomes
#
#   mask = scalar.string.suffix_mask(word) {suffixes: [s0, s1, ...]}   (right after `word` is made)
#   endswith(word, s_i)  ->  scalar.int.test_bit(mask) {bit: i}
#
# where suffix_mask walks the word's last bytes once down a trie of the reversed suffixes, built at
# compile time and emitted as nested switches (cppbackend), setting the bit of every suffix that
# ends there. Every bit is exactly that endswith's answer (a byte-wise suffix test, as endswith is:
# for UTF-8 text the same as character-wise), so no control flow changes: the tests stay where
# they were, in their order, and only stop re-reading the word. Part of the "structure" pass.
# ---------------------------------------------------------------------
from hipy import ir
from hipy.opt.escape_analysis import _all_ops

MIN_GROUP = 3


def _blocks_with_ops(block):
    yield block
    for op in block.ops:
        for nb in op.get_nested_blocks():
            yield from _blocks_with_ops(nb)


def apply(module: ir.Module):
    for fn in module.block.ops:
        if not isinstance(fn, ir.Function):
            continue
        groups = {}
        for op in _all_ops(fn.body):
            if (isinstance(op, ir.CallBuiltin) and op.name == "scalar.string.endswith" and len(op.args) == 2
                    and not op.attributes and isinstance(op.args[1].producer, ir.Constant)
                    and isinstance(op.args[1].producer.v, str)):
                groups.setdefault(op.args[0], []).append(op)
        if not groups:
            continue
        where = {}          # op -> the block holding it
        for b in _blocks_with_ops(fn.body):
            for op in b.ops:
                where[op] = b
        for word, ops in groups.items():
            suffixes = []
            for op in ops:
                c = op.args[1].producer.v
                if c not in suffixes:
                    suffixes.append(c)
            if len(suffixes) < MIN_GROUP or len(suffixes) > 64:
                continue
            mask_op = ir.CallBuiltin(ir.Block(), "scalar.string.suffix_mask", [word], ir.int,
                                     attributes={"suffixes": [s.encode() for s in suffixes]})
            producer = word.producer
            if producer in where:
                b = where[producer]
                b.ops.insert(b.ops.index(producer) + 1, mask_op)
            elif word in fn.args:
                fn.body.ops.insert(0, mask_op)
            else:
                continue
            for op in ops:
                b = where[op]
                new = ir.CallBuiltin(ir.Block(), "scalar.int.test_bit", [mask_op.result], ir.bool,
                                     attributes={"bit": suffixes.index(op.args[1].producer.v)})
                new.result = op.result
                op.result.producer = new
                b.ops[b.ops.index(op)] = new
    return module
