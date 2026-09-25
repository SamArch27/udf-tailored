import hipy.ir as ir


def insert_free_func(fn: ir.Function):
    free_ops = []
    used = set()
    for op in reversed(fn.body.ops):
        local_free_ops = []
        if not (isinstance(op, ir.Return) or isinstance(op, ir.Yield)):
            used_values = op.get_used_values()
            for v in used_values:
                if v not in used:
                    used.add(v)
                    # A value whose producer is the ir.Function itself
                    # (rather than an ir.Operation) is one of the
                    # function's own parameters, e.g. fn.args[i] -- see
                    # ir.Function.__init__, which builds each arg as
                    # SSAValue(argt, self). Parameters for list/set/
                    # dict/array/column/table are generated as `const
                    # T&` (see generate_param_type), so emitting a Free
                    # for one would try to call the non-const .reset()
                    # on a const reference -- a compile error -- and
                    # even where a parameter isn't const-ref, freeing
                    # it here would drop the *caller's* reference to an
                    # object the caller still owns. Only values this
                    # function itself produced are ever safe to free.
                    if isinstance(v.producer, ir.Function):
                        continue
                    local_free_ops.append(v)
        free_ops.append(local_free_ops)
    new_block = ir.Block()
    for op, free in zip(fn.body.ops, reversed(free_ops)):
        new_block.ops.append(op)
        for free in free:
            ir.Free(new_block, free)
    fn.body = new_block


def run(module: ir.Module):
    for fn in module.block.ops:
        insert_free_func(fn)
