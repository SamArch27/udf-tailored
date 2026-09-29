from hipy.opt.pattern_rewriter import PatternRewriter,RewritePattern
import hipy.ir as ir


class RecordGetPattern(RewritePattern):
    def rewrite(self, op: ir.Operation, rewriter: PatternRewriter):
        match op:
            case ir.RecordGet(member=member, record=record):
                match record.producer:
                    case ir.MakeRecord(values=values):
                        for m,v in values.items():
                            if m== member:
                                rewriter.replace_with_value(op, v)
                                return True
        return False


class ConcatEmptyStringPattern(RewritePattern):
    """scalar.string.concatenate(a, b) where one operand is provably the
    empty string ("" as a compile-time ir.Constant) simplifies to just
    the other operand -- concatenating "" is a no-op at the value level,
    but cppbackend's concat() always materializes a brand-new owned
    std::string copy of the non-empty side regardless, which is a full,
    pointless byte-copy whenever the identity is knowable here.

    This isn't a rare shape: every "".join(...)/str.join accumulator
    (see hipy/lib/builtins.py's join) starts from exactly this literal,
    so this fires at least once per join call -- and for a join over a
    single element (the shape print(x) always lowers through, since
    print joins its stringified args with " "), it removes the *only*
    concatenation in the whole call, eliminating a full copy of the
    entire result string on every print() in the compiled program.

    Runs during canonicalize(), before escape_analysis/view_analysis (so
    later passes see the simplified graph, and the replaced-away
    concatenate op itself never needs its own container/view analysis)
    and before eliminate_dead_code (which sweeps away the now-unused
    Constant("") producer if nothing else in the module still
    references it)."""
    def rewrite(self, op: ir.Operation, rewriter: PatternRewriter):
        match op:
            case ir.CallBuiltin(name="scalar.string.concatenate", args=[a, b]):
                if isinstance(a.producer, ir.Constant) and a.producer.v == "":
                    rewriter.replace_with_value(op, b)
                    return True
                if isinstance(b.producer, ir.Constant) and b.producer.v == "":
                    rewriter.replace_with_value(op, a)
                    return True
        return False


def canonicalize(module: ir.Module):
    rewriter = PatternRewriter([RecordGetPattern(), ConcatEmptyStringPattern()], module)
    rewriter.rewrite()
    return module