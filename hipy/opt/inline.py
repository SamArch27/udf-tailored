from hipy.opt.pattern_rewriter import PatternRewriter,RewritePattern
import hipy.ir as ir


def _call_targets(block: ir.Block):
    for op in block.ops:
        match op:
            case ir.Call(name=fn_name):
                yield fn_name
        for nested in op.get_nested_blocks():
            yield from _call_targets(nested)


def _recursive_functions(module: ir.Module):
    """Names of every function that is (directly or through a cycle of
    other functions) reachable from itself via ir.Call edges.

    InlineFunc below splices a callee's body into the caller in place,
    and the newly-spliced ir.Call ops get requeued by the rewriter --
    so inlining a call that's part of a cycle would just keep
    re-inlining forever. Precomputing this set once and refusing to
    inline any Call whose target is in it is what makes InlineFunc
    terminate regardless of how deep or mutual the recursion is.
    """
    edges = {}
    for fn in module.block.ops:
        edges[fn.name] = set(_call_targets(fn.body))

    recursive = set()
    for start in edges:
        stack = [start]
        seen = set()
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            for callee in edges.get(name, ()):
                if callee == start:
                    recursive.add(start)
                elif callee not in seen:
                    stack.append(callee)
    return recursive


class InlineFunc(RewritePattern):
    def __init__(self, recursive_functions):
        self.recursive_functions = recursive_functions

    def rewrite(self, op: ir.Operation, rewriter: PatternRewriter):
        match op:
            case ir.Call(name=fn_name, args=args):
                if fn_name in self.recursive_functions:
                    return False
                fn = rewriter.module.func(fn_name)
                returns = [fn_op for fn_op in fn.body.ops if isinstance(fn_op, ir.Return)]
                if len(returns) != 1:
                    # Every function HiPy's own tracer produces has
                    # exactly one top-level Return (branches are merged
                    # before the function body ends) -- this only
                    # trips for something outside that invariant, and
                    # the single-Return assumption below isn't safe
                    # for it, so leave the Call alone rather than
                    # mis-inline it.
                    return False
                mapping = {p: a for p, a in zip(fn.args, args)}
                for fn_op in fn.body.ops:
                    match fn_op:
                        case ir.Return(values=[v]):
                            rewriter.replace_with_value(op, mapping[v])
                        case _:
                            fn_op.clone(rewriter.before_current(), mapping)
                return True


def run(module: ir.Module):
    rewriter = PatternRewriter([InlineFunc(_recursive_functions(module))], module)
    rewriter.rewrite()
    return module
