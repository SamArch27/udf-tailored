import re
import abc
import ast
import builtins
import copy
import inspect
import sys
import textwrap
import time

from hipy import ir
from hipy.function import HLCFunction
from hipy.context import Context, ValueAlias, NestedValueAlias, ConvertedToPython, ValUsage

import networkx as nx


class StageContext:
    def __init__(self, block, globals, nested, current_functions):
        self.block = block
        self.globals = globals
        self.available_variables = set()
        self.nested = nested
        self.action_id = 0
        self.current_functions = current_functions


def stage_expr_list(expr_list, context: StageContext, lineno, col_offset):
    res = []
    for expr in expr_list:
        res.append(stage_expr(expr, context))
    return ast.List(elts=res, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)


def stage_context_call(name, kwargs, lineno, col_offset, context: StageContext):
    kwargs["_action_id"] = ast.Constant(value=context.action_id, lineno=lineno, col_offset=col_offset)
    context.action_id += 1
    return ast.Call(
        func=ast.Attribute(value=ast.Name(id="_context", ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                           attr=name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
        keywords=[ast.keyword(arg=k, value=v, lineno=lineno, col_offset=col_offset) for k, v in
                  kwargs.items()],
        args=[], lineno=lineno, col_offset=col_offset)


def get_aug_method(op):
    match op:
        case ast.Add():
            return "__iadd__"
        case ast.Sub():
            return "__isub__"
        case ast.Mult():
            return "__imul__"
        case ast.Div():
            return "__itruediv__"
        case ast.Mod():
            return "__imod__"
        case ast.Pow():
            return "__ipow__"
        case ast.LShift():
            return "__ilshift__"
        case ast.RShift():
            return "__irshift__"
        case ast.BitOr():
            return "__ior__"
        case ast.BitXor():
            return "__ixor__"
        case ast.BitAnd():
            return "__iand__"
        case ast.FloorDiv():
            return "__ifloordiv__"
        case _:
            raise NotImplementedError()


def get_binop_methods(op):
    match op:
        case ast.Add():
            return "__add__", "__radd__"
        case ast.Sub():
            return "__sub__", "__rsub__"
        case ast.Mult():
            return "__mul__", "__rmul__"
        case ast.Div():
            return "__truediv__", "__rtruediv__"
        case ast.Mod():
            return "__mod__", "__rmod__"
        case ast.Pow():
            return "__pow__", "__rpow__"
        case ast.LShift():
            return "__lshift__", "__rlshift__"
        case ast.RShift():
            return "__rshift__", "__rrshift__"
        case ast.BitOr():
            return "__or__", "__ror__"
        case ast.BitXor():
            return "__xor__", "__rxor__"
        case ast.BitAnd():
            return "__and__", "__rand__"
        case ast.FloorDiv():
            return "__floordiv__", "__rfloordiv__"
        case ast.Eq():
            return "__eq__", "__eq__"
        case ast.NotEq():
            return "__ne__", "__ne__"
        case ast.Lt():
            return "__lt__", "__gt__"
        case ast.LtE():
            return "__le__", "__ge__"
        case ast.Gt():
            return "__gt__", "__lt__"
        case ast.GtE():
            return "__ge__", "__le__"

        case _:
            raise NotImplementedError()


tmp_name_counter = 0


def get_tmp_name():
    global tmp_name_counter
    tmp_name_counter += 1
    return f"__hipy_tmp_var_{tmp_name_counter}"


lambda_fn_counter = 0


class BindFreeVars(ast.NodeTransformer):
    def __init__(self, available_variables, not_bind, lineno, col_offset):
        self.ids = set()
        self.available_variables = available_variables
        self.not_bind = not_bind
        self.lineno = lineno
        self.col_offset = col_offset

    def visit_Name(self, node):
        if node.id in self.available_variables and node.id not in self.not_bind:
            self.ids.add(node.id)
            return ast.Subscript(
                value=ast.Name(id="__closure__", ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
                slice=ast.Constant(value=node.id, lineno=self.lineno, col_offset=self.col_offset), lineno=self.lineno,
                col_offset=self.col_offset, ctx=ast.Load())
        else:
            return node


def _call(name, args, lineno, col_offset):
    return ast.Call(func=ast.Name(id=name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset), args=args,
                    keywords=[], lineno=lineno, col_offset=col_offset)


def _concat(parts, lineno, col_offset):
    """parts (str-valued expressions) joined by +, or "" for none."""
    if not parts:
        return ast.Constant(value="", lineno=lineno, col_offset=col_offset)
    out = parts[0]
    for p in parts[1:]:
        out = ast.BinOp(left=out, op=ast.Add(), right=p, lineno=lineno, col_offset=col_offset)
    return out


def _fstring_parts(expr, lineno, col_offset):
    """An f-string as the str-valued pieces it joins: its text, and each {value!conv:spec} as
    format(value, spec) -- str(value) for no spec, which is format(value, "") for the builtin
    types (a spec with {...} in it is not compiled)."""
    parts = []
    for v in expr.values:
        match v:
            case ast.Constant(value=text):
                if text:
                    parts.append(ast.Constant(value=text, lineno=lineno, col_offset=col_offset))
            case ast.FormattedValue(value=value, conversion=conversion, format_spec=spec):
                if conversion == ord("r"):
                    value = _call("repr", [value], lineno, col_offset)
                elif conversion == ord("s"):
                    value = _call("str", [value], lineno, col_offset)
                elif conversion == ord("a"):
                    raise NotImplementedError("f-string !a conversion")
                if spec is None:
                    parts.append(_call("str", [value], lineno, col_offset))
                else:
                    if not all(isinstance(x, ast.Constant) for x in spec.values):
                        raise NotImplementedError("f-string with a format spec computed at run time")
                    text = "".join(x.value for x in spec.values)
                    parts.append(_call("format", [value, ast.Constant(value=text, lineno=lineno, col_offset=col_offset)],
                                       lineno, col_offset))
            case _:
                raise NotImplementedError(f"f-string part {type(v).__name__}")
    return parts


# "..." % args: Python's printf-style conversions, the ones compiled
_PERCENT = re.compile(r"%(?P<flags>[-+ #0]*)(?P<width>\d+)?(?:\.(?P<prec>\d+))?(?P<conv>[diouxXeEfFgGcrsa%])")


def _percent_parts(fmt, args, lineno, col_offset):
    """fmt % args as str-valued pieces: each conversion as format() of its argument with the
    same flags (%d of int(arg), %f of float(arg), %s of str(arg)), the text between as is."""
    parts, pos, k = [], 0, 0
    for m in _PERCENT.finditer(fmt):
        if m.start() > pos:
            parts.append(ast.Constant(value=fmt[pos:m.start()], lineno=lineno, col_offset=col_offset))
        pos = m.end()
        conv, flags, width, prec = m.group("conv"), m.group("flags"), m.group("width") or "", m.group("prec")
        if conv == "%":
            parts.append(ast.Constant(value="%", lineno=lineno, col_offset=col_offset))
            continue
        if k >= len(args) or "#" in flags or conv not in "disfF":
            raise NotImplementedError(f"%-format {m.group(0)!r}")
        arg = args[k]
        k += 1
        align = "<" if "-" in flags else ""
        sign = "+" if "+" in flags else " " if " " in flags else ""
        zero = "0" if "0" in flags and not align and conv != "s" else ""
        if conv in "di":
            if prec is not None:
                raise NotImplementedError(f"%-format {m.group(0)!r}")
            spec = f"{align}{sign}{zero}{width}d"
            value = _call("int", [arg], lineno, col_offset)
        elif conv in "fF":
            spec = f"{align}{sign}{zero}{width}.{prec if prec is not None else 6}{conv}"
            value = _call("float", [arg], lineno, col_offset)
        else:
            if sign:
                raise NotImplementedError(f"%-format {m.group(0)!r}")
            spec = f"{'<' if align else '>' if width else ''}{width}" + (f".{prec}" if prec is not None else "")
            value = _call("str", [arg], lineno, col_offset)
        parts.append(_call("format", [value, ast.Constant(value=spec, lineno=lineno, col_offset=col_offset)],
                           lineno, col_offset) if spec else value)
    if fmt[pos:]:
        if "%" in fmt[pos:]:
            raise NotImplementedError(f"%-format {fmt[pos:]!r}")
        parts.append(ast.Constant(value=fmt[pos:], lineno=lineno, col_offset=col_offset))
    if k != len(args):
        raise NotImplementedError("%-format: not all arguments converted")
    return parts


def stage_expr(expr, context: StageContext):
    match expr:
        case ast.JoinedStr(lineno=lineno, col_offset=col_offset):
            return stage_expr(_concat(_fstring_parts(expr, lineno, col_offset), lineno, col_offset), context)
        case ast.BinOp(left=ast.Constant(value=fmt), op=ast.Mod(), right=right, lineno=lineno, col_offset=col_offset) \
                if isinstance(fmt, str):
            # ("..." % (a, b) / "..." % a, the format a constant: format() of each argument)
            args = right.elts if isinstance(right, ast.Tuple) else [right]
            return stage_expr(_concat(_percent_parts(fmt, args, lineno, col_offset), lineno, col_offset), context)
        case ast.Constant(value=val, lineno=lineno, col_offset=col_offset):
            return stage_context_call("constant",
                                      {"val": ast.Constant(value=val, lineno=lineno, col_offset=col_offset)}, lineno,
                                      col_offset, context)
        case ast.Attribute(value=value, attr=attr, lineno=lineno, col_offset=col_offset):
            return stage_context_call("get_attr",
                                      {"val": stage_expr(value, context),
                                       "attr": ast.Constant(value=attr, lineno=lineno, col_offset=col_offset)},
                                      lineno, col_offset, context)
        case ast.List(elts=elts, ctx=ctx, lineno=lineno, col_offset=col_offset):
            return stage_context_call("create_list",
                                      {"elts": stage_expr_list(elts, context, lineno, col_offset)}, lineno, col_offset,
                                      context)

        case ast.ListComp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=targetname), iter=iter, ifs=ifs)],
                          lineno=lineno, col_offset=col_offset) | \
             ast.GeneratorExp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=targetname), iter=iter, ifs=ifs)],
                              lineno=lineno, col_offset=col_offset):
            # A generator expression (`(EXPR for x in y)`) desugars
            # exactly like a list comprehension here: builds an eager
            # list rather than a lazy iterator. That's an observable
            # difference for infinite/side-effecting generators consumed
            # partially or repeatedly, but not for the actual use case
            # this exists for (e.g. `Counter(w.lower() for w in words)`,
            # a generator expression passed as a function's sole
            # argument and consumed exactly once, immediately, in full).
            def wrap_ifs(ifs, expr):
                if len(ifs) == 0:
                    return ast.Expr(value=expr, lineno=lineno, col_offset=col_offset)
                else:
                    return ast.If(test=ifs[0], body=[wrap_ifs(ifs[1:], expr)], orelse=[], lineno=lineno,
                                  col_offset=col_offset)

            list_var = get_tmp_name()
            assign_empty_list = ast.Assign(
                targets=[ast.Name(list_var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                value=ast.List(elts=[], ctx=ast.Load(), lineno=lineno, col_offset=col_offset), lineno=lineno,
                col_offset=col_offset)
            list_val = ast.Name(id=list_var, lineno=lineno, col_offset=col_offset, ctx=ast.Load())
            forStmt = ast.For(target=ast.Name(targetname, ctx=ast.Store(), lineno=lineno, col_offset=col_offset),
                              iter=iter,
                              body=[wrap_ifs(ifs, ast.Call(
                                  func=ast.Attribute(value=list_val, attr="append", lineno=lineno,
                                                     col_offset=col_offset,
                                                     ctx=ast.Load()),
                                  args=[elt], keywords=[], lineno=lineno, col_offset=col_offset))], orelse=[],
                              lineno=lineno, col_offset=col_offset)
            stage_stmt(assign_empty_list, context)
            stage_stmt(forStmt, context)
            return stage_context_call("get_by_name",
                                      {"val": list_val,
                                       "name": ast.Constant(list_var, lineno=lineno, col_offset=col_offset)},
                                      lineno, col_offset, context)
        case ast.DictComp(key=key_expr, value=value_expr,
                          generators=[ast.comprehension(target=ast.Name(id=targetname), iter=iter, ifs=ifs)],
                          lineno=lineno, col_offset=col_offset):
            def wrap_ifs(ifs, expr):
                if len(ifs) == 0:
                    return ast.Expr(value=expr, lineno=lineno, col_offset=col_offset)
                else:
                    return ast.If(test=ifs[0], body=[wrap_ifs(ifs[1:], expr)], orelse=[], lineno=lineno,
                                  col_offset=col_offset)

            dict_var = get_tmp_name()
            assign_empty_dict = ast.Assign(
                targets=[ast.Name(dict_var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                value=ast.Dict(keys=[], values=[], ctx=ast.Load(), lineno=lineno, col_offset=col_offset), lineno=lineno,
                col_offset=col_offset)
            dict_val = ast.Name(id=dict_var, lineno=lineno, col_offset=col_offset, ctx=ast.Load())
            forStmt = ast.For(target=ast.Name(targetname, ctx=ast.Store(), lineno=lineno, col_offset=col_offset),
                              iter=iter,
                              body=[wrap_ifs(ifs, ast.Call(
                                  func=ast.Attribute(value=dict_val, attr="__setitem__", lineno=lineno,
                                                     col_offset=col_offset,
                                                     ctx=ast.Load()),
                                  args=[key_expr, value_expr], keywords=[], lineno=lineno, col_offset=col_offset))],
                              orelse=[], lineno=lineno, col_offset=col_offset)
            stage_stmt(assign_empty_dict, context)
            stage_stmt(forStmt, context)
            return stage_context_call("get_by_name",
                                      {"val": dict_val,
                                       "name": ast.Constant(dict_var, lineno=lineno, col_offset=col_offset)},
                                      lineno, col_offset, context)

        case ast.Slice(lower=start, upper=stop, step=step, lineno=lineno, col_offset=col_offset):
            if start is None:
                start = ast.Constant(value=None, lineno=lineno, col_offset=col_offset)
            if stop is None:
                stop = ast.Constant(value=None, lineno=lineno, col_offset=col_offset)
            if step is None:
                step = ast.Constant(value=None, lineno=lineno, col_offset=col_offset)

            return stage_context_call("create_slice",
                                      {"start": stage_expr(start, context), "stop": stage_expr(stop, context),
                                       "step": stage_expr(step, context)}, lineno, col_offset, context)

        case ast.Dict(keys=keys, values=values, lineno=lineno, col_offset=col_offset):
            return stage_context_call("create_dict",
                                      {"keys": stage_expr_list(keys, context, lineno, col_offset),
                                       "values": stage_expr_list(values, context, lineno, col_offset)}, lineno,
                                      col_offset, context)
        case ast.Tuple(elts=elts, ctx=ctx, lineno=lineno, col_offset=col_offset):
            return stage_context_call("create_tuple",
                                      {"elts": stage_expr_list(elts, context, lineno, col_offset)}, lineno, col_offset,
                                      context)
        case ast.Subscript(value=value, slice=slice, ctx=ctx, lineno=lineno, col_offset=col_offset):
            return stage_context_call("get_item",
                                      {"val": stage_expr(value, context), "item": stage_expr(slice, context)},
                                      lineno, col_offset, context)
        case ast.Name(lineno=lineno, col_offset=col_offset, id=id):
            if id in context.current_functions:
                return stage_context_call("get_recursive_raw", {
                    "module": ast.Name(id="__name__", ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                    "func": ast.Constant(value=id, lineno=lineno, col_offset=col_offset)
                }, lineno, col_offset, context)
            else:
                return stage_context_call("get_by_name",
                                          {"val": expr, "name": ast.Constant(id, lineno=lineno, col_offset=col_offset)},
                                          lineno, col_offset, context)
        case ast.Compare(left=ast.Call(func=ast.Name(id="type", ctx=ast.Load()), args=[value_expr], keywords=[]),
                         ops=[ast.Eq()], comparators=[cls_expr],
                         lineno=lineno, col_offset=col_offset):
            # `type(x) == T` (the other common idiom for a runtime type
            # check besides isinstance -- e.g. jaccard.py's `type(x) ==
            # list`) has the identical problem isinstance(...) does: type
            # isn't defined in hipy.lib.builtins either, so type(x) would
            # otherwise resolve to genuine Python's type(), called on a
            # boxed/traced HiPy value -- never compile-time-foldable.
            # Treated as equivalent to isinstance(x, T) here (no
            # subclassing distinctions arise for any of the concrete
            # types this compiles, so the two checks agree in practice).
            return stage_context_call("isa",
                                      {"value": stage_expr(value_expr, context),
                                       "cls": stage_expr(cls_expr, context)},
                                      lineno, col_offset, context)
        case ast.Call(func=ast.Name(id="isinstance", ctx=ast.Load()),
                      args=[value_expr, cls_expr], keywords=[],
                      lineno=lineno, col_offset=col_offset):
            # isinstance isn't defined anywhere in hipy.lib.builtins (see
            # Context.isa's own docstring for why it can't safely be), so
            # without this, `isinstance(x, T)` in traced source would
            # fall through to genuine Python's isinstance, called on a
            # boxed/traced HiPy value object -- always False, and
            # resolved as an opaque runtime Python call rather than a
            # compile-time check, so it could never fold a branch away.
            # Staged directly via Context.isa instead: a genuine
            # compile-time check against the value's *static* HiPy type,
            # letting `if isinstance(data, list): ...` in an unmodified
            # UDF's own source correctly discard the branch that doesn't
            # apply once data's concrete type is fixed by tracing (e.g.
            # jsonparse's dict/list variants). Both arguments are staged
            # here first (unlike get_by_name-style calls, Context.isa
            # expects already-wrapped ValueHolders, matching how
            # intrinsics.isa's existing callers reach it via ordinary
            # function-call argument staging).
            return stage_context_call("isa",
                                      {"value": stage_expr(value_expr, context),
                                       "cls": stage_expr(cls_expr, context)},
                                      lineno, col_offset, context)
        case ast.Call(func=func, args=args, keywords=keywords, lineno=lineno, col_offset=col_offset):
            is_tail_call = getattr(expr, "_hipy_tail", False)    # (`expr` is reused by the loop below)
            is_only_tested = getattr(expr, "_hipy_truthy", False)

            # print("keywords", keywords)
            staged_args_ = []
            for expr in args:
                match expr:
                    case ast.Starred(value=value, lineno=lineno, col_offset=col_offset, ctx=ast.Load()):
                        unpack_call = stage_context_call("const_unpack", {"val": stage_expr(value, context)},
                                                         lineno, col_offset, context)
                        tmp_var = get_tmp_name()
                        context.block.append(
                            ast.Assign(
                                targets=[ast.Name(id=tmp_var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                                value=unpack_call, lineno=lineno, col_offset=col_offset))
                        staged_args_.append(ast.Starred(
                            value=ast.Name(id=tmp_var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                            lineno=lineno, col_offset=col_offset, ctx=ast.Load()))

                    case _:
                        staged_args_.append(stage_expr(expr, context))
            staged_args = ast.List(elts=staged_args_, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)

            call_kwargs = {
                "fn": stage_expr(func, context),
                "args": staged_args,
                "kwargs": ast.Dict(
                    keys=[ast.Constant(value=k.arg, lineno=lineno, col_offset=col_offset) for
                          k in
                          keywords], values=[stage_expr(k.value, context) for k in keywords],
                    lineno=lineno, col_offset=col_offset)
            }
            if is_tail_call:
                # `return f(...)`: what f returns is returned as is (see Context._settle_none)
                call_kwargs["_tail"] = ast.Constant(value=True, lineno=lineno, col_offset=col_offset)
            elif is_only_tested:
                # `if f(...):`, `f(...) or x`: only whether the result is true matters
                call_kwargs["_truthy"] = ast.Constant(value=True, lineno=lineno, col_offset=col_offset)
            return stage_context_call("perform_call", call_kwargs, lineno, col_offset, context)
        case ast.BinOp(left=left, op=op, right=right, lineno=lineno, col_offset=col_offset):
            left_method, right_method = get_binop_methods(op)

            return stage_context_call("perform_binop",
                                      {
                                          "left": stage_expr(left, context),
                                          "right": stage_expr(right, context),
                                          "left_method": ast.Constant(value=left_method, lineno=lineno,
                                                                      col_offset=col_offset),
                                          "right_method": ast.Constant(value=right_method, lineno=lineno,
                                                                       col_offset=col_offset)
                                      }, lineno, col_offset, context)
        case ast.BoolOp(op=op, values=[l, r], lineno=lineno, col_offset=col_offset):
            if not isinstance(op, (ast.And, ast.Or)):
                raise NotImplementedError()
            # The right operand is staged as a function: Context.bool_op decides whether to
            # evaluate it right away (plain compiles) or only when Python would (code compiled
            # with a Python fallback, where `a and b` / `a or b` must be exactly Python's).
            only_tested = getattr(expr, "_hipy_bool_ctx", False)
            analyzer = VariableAnalyzer()
            analyzer.visit(r)
            required_variables = sorted(analyzer.read_variables.intersection(context.available_variables))
            tmp_variable = get_tmp_name()
            right_fn = stage_tmp_function([ast.Assign(
                targets=[ast.Name(id=tmp_variable, lineno=lineno, col_offset=col_offset, ctx=ast.Store())], value=r,
                lineno=lineno, col_offset=col_offset)], required_variables, [tmp_variable], context, lineno,
                col_offset)
            return stage_context_call("bool_op", {
                "is_and": ast.Constant(value=isinstance(op, ast.And), lineno=lineno, col_offset=col_offset),
                "left": stage_expr(l, context),
                "rightfn": right_fn,
                "inputs": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                          required_variables],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "only_tested": ast.Constant(value=only_tested, lineno=lineno, col_offset=col_offset),
            }, lineno, col_offset, context)
        case ast.BoolOp(op=op, values=values, lineno=lineno, col_offset=col_offset):
            only_tested = getattr(expr, "_hipy_bool_ctx", False)
            val = values[0]
            for v in values[1:]:
                val = ast.BoolOp(op=op, values=[val, v], lineno=lineno, col_offset=col_offset)
                val._hipy_bool_ctx = only_tested
            return stage_expr(val, context)

        case ast.Compare(left=left, ops=[ast.Is()], comparators=[right], lineno=lineno, col_offset=col_offset):
            return stage_context_call("is_", {
                "left": stage_expr(left, context),
                "right": stage_expr(right, context)
            }, lineno, col_offset, context)
        case ast.Compare(left=left, ops=[ast.IsNot()], comparators=[right], lineno=lineno, col_offset=col_offset):
            return stage_expr(ast.UnaryOp(op=ast.Not(),
                                          operand=ast.Compare(left=left, ops=[ast.Is()], comparators=[right],
                                                              lineno=lineno, col_offset=col_offset), lineno=lineno,
                                          col_offset=col_offset), context)
        case ast.Compare(left=left, ops=[ast.NotIn()], comparators=[right], lineno=lineno, col_offset=col_offset):
            return stage_expr(ast.UnaryOp(op=ast.Not(),
                                          operand=ast.Compare(left=left, ops=[ast.In()], comparators=[right],
                                                              lineno=lineno, col_offset=col_offset), lineno=lineno,
                                          col_offset=col_offset), context)
        case ast.Compare(left=left, ops=[ast.In()], comparators=[right], lineno=lineno, col_offset=col_offset):
            return stage_context_call("in_", {
                "left": stage_expr(left, context),
                "right": stage_expr(right, context)
            }, lineno, col_offset, context)
        case ast.Compare(left=left, ops=[op], comparators=[right], lineno=lineno, col_offset=col_offset):
            left_method, right_method = get_binop_methods(op)

            return stage_context_call("perform_binop",
                                      {
                                          "left": stage_expr(left, context),
                                          "right": stage_expr(right, context),
                                          "left_method": ast.Constant(value=left_method, lineno=lineno,
                                                                      col_offset=col_offset),
                                          "right_method": ast.Constant(value=right_method, lineno=lineno,
                                                                       col_offset=col_offset)
                                      }, lineno, col_offset, context)
        case ast.Compare(left=left, ops=op_list, comparators=comp_list, lineno=lineno, col_offset=col_offset):
            comparisons = []
            last = left
            for i in range(len(op_list)):
                comparisons.append(ast.Compare(left=last, ops=[op_list[i]], comparators=[comp_list[i]], lineno=lineno,
                                               col_offset=col_offset))
                last = comp_list[i]
            return stage_expr(ast.BoolOp(op=ast.And(), values=comparisons, lineno=lineno, col_offset=col_offset),
                              context)
        case ast.UnaryOp(op=op, operand=operand, lineno=lineno, col_offset=col_offset):
            match op:
                case ast.Not():
                    return stage_context_call("bool_not", {
                        "arg": stage_expr(operand, context)
                    }, lineno, col_offset, context)
                case ast.USub():
                    return stage_context_call("neg_", {
                        "arg": stage_expr(operand, context)
                    }, lineno, col_offset, context)
                case ast.Invert():
                    return stage_context_call("invert_", {
                        "arg": stage_expr(operand, context)
                    }, lineno, col_offset, context)
                case _:
                    raise NotImplementedError()
            # case ast.Constant(value=val, lineno=lineno, col_offset=col_offset):
            #    return ast.Call()
        case ast.IfExp(test=test, body=body, orelse=orelse, lineno=lineno, col_offset=col_offset):
            available_variables = context.available_variables
            body_analyzer = VariableAnalyzer()
            else_analyzer = VariableAnalyzer()
            body_analyzer.visit(body)
            else_analyzer.visit(orelse)
            required_variables = list(
                (body_analyzer.read_variables.union(else_analyzer.read_variables)).intersection(available_variables))
            tmp_variable = get_tmp_name()
            changed_variables = [tmp_variable]
            if_fn = stage_tmp_function([ast.Assign(
                targets=[ast.Name(id=tmp_variable, lineno=lineno, col_offset=col_offset, ctx=ast.Store())], value=body,
                lineno=lineno, col_offset=col_offset)], required_variables, changed_variables, context, lineno,
                col_offset)
            else_fn = stage_tmp_function([ast.Assign(
                targets=[ast.Name(id=tmp_variable, lineno=lineno, col_offset=col_offset, ctx=ast.Store())],
                value=orelse, lineno=lineno, col_offset=col_offset)], required_variables, changed_variables, context,
                lineno, col_offset)
            return ast.Subscript(value=stage_context_call("_if", {
                "cond": stage_expr(test, context), "bodyfn": if_fn, "elsefn": else_fn, "inputs": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                          required_variables],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
            }, lineno, col_offset, context), slice=ast.Constant(value=0, lineno=lineno, col_offset=col_offset),
                                 lineno=lineno,
                                 col_offset=col_offset, ctx=ast.Load())
        case ast.Lambda(args=args, body=body, lineno=lineno, col_offset=col_offset):
            available_variables = context.available_variables
            lambda_arg_names = [arg.arg for arg in args.args]  # todo: handle other types of args

            binder = BindFreeVars(available_variables, lambda_arg_names, lineno, col_offset)
            implicit_closure_body = copy.deepcopy(body)
            explicit_closure_body = binder.visit(body)

            global lambda_fn_counter
            lambda_fn_counter += 1
            lambda_funcname = f"__hipy_lambda_fn{lambda_fn_counter}"
            lambda_funcname_explicit = f"__hipy_lambda_fn_explicit{lambda_fn_counter}"
            lambda_funcname_explicit_staged = f"__hipy_lambda_fn_explicit_staged{lambda_fn_counter}"
            explicit_args = copy.deepcopy(args)
            explicit_args.kwonlyargs.append(
                ast.arg(arg="__closure__", annotation=None, lineno=lineno, col_offset=col_offset))
            explicit_args.kw_defaults.append(ast.Constant(value=None, lineno=lineno, col_offset=col_offset))

            explicit_funcdef = ast.FunctionDef(name=lambda_funcname_explicit, args=explicit_args,
                                               body=[ast.Return(value=explicit_closure_body, lineno=lineno,
                                                                col_offset=col_offset)],
                                               lineno=lineno, col_offset=col_offset, decorator_list=[])
            explicit_staged_funcdef = ast.FunctionDef(name=lambda_funcname_explicit_staged, args=explicit_args,
                                                      body=[ast.Return(value=explicit_closure_body, lineno=lineno,
                                                                       col_offset=col_offset)],
                                                      lineno=lineno, col_offset=col_offset, decorator_list=[])

            staged_funcdef = ast.FunctionDef(name=lambda_funcname, args=args,
                                             body=[ast.Return(value=implicit_closure_body, lineno=lineno,
                                                              col_offset=col_offset)],
                                             lineno=lineno, col_offset=col_offset, decorator_list=[])
            staged_funcdef = stage_function(staged_funcdef, context.globals, nested=False, outer_context=context)
            explicit_staged_funcdef = stage_function(explicit_staged_funcdef, context.globals, nested=False,
                                                     outer_context=context)
            context.block.append(explicit_staged_funcdef)
            context.block.append(staged_funcdef)
            closure_var_list = list(binder.ids)
            closure_obj = ast.Dict(
                keys=[ast.Constant(value=var, lineno=lineno, col_offset=col_offset) for var in closure_var_list],
                values=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                        closure_var_list], lineno=lineno, col_offset=col_offset)

            explicit_staged_funcref = ast.Name(id=lambda_funcname_explicit_staged, ctx=ast.Load(), lineno=lineno,
                                               col_offset=col_offset)
            bind_python_lambda = ast.Lambda(
                args=ast.arguments(
                    args=[ast.arg(arg='__hipy_fn__', annotation=None, lineno=lineno, col_offset=col_offset)],
                    posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                body=ast.Call(func=ast.Name(id='__hipy_fn__', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                              args=[closure_obj,
                                    ast.Constant(value=ast.unparse(explicit_funcdef), lineno=lineno,
                                                 col_offset=col_offset),
                                    ast.Constant(value=lambda_funcname_explicit, lineno=lineno, col_offset=col_offset)],
                              keywords=[],
                              lineno=lineno, col_offset=col_offset), lineno=lineno,
                col_offset=col_offset)
            bind_staged_lambda = ast.Lambda(
                args=ast.arguments(
                    args=[ast.arg(arg='__hipy_fn__', annotation=None, lineno=lineno, col_offset=col_offset)],
                    posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                body=ast.Call(func=ast.Name(id='__hipy_fn__', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                              args=[closure_obj, explicit_staged_funcref], keywords=[], lineno=lineno,
                              col_offset=col_offset),
                lineno=lineno,
                col_offset=col_offset)
            return stage_context_call("create_lambda", {
                "staged": ast.Name(id=lambda_funcname, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "bind_python": bind_python_lambda,
                "bind_staged": bind_staged_lambda}, lineno, col_offset, context)
        case _:
            print("unhandled expr", type(expr))
            raise NotImplementedError()


class VariableAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.read_variables = set()
        self.written_variables = set()
        self.not_track_write=0

    def visit_Name(self, node):
        self.read_variables.add(node.id)
        if isinstance(node.ctx, ast.Store):
            if self.not_track_write==0:
                self.written_variables.add(node.id)


    def handle_import_alias(self, alias):
        match alias:
            case ast.alias(name=name, asname=asname):
                if asname is None:
                    self.written_variables.add(name)
                else:
                    self.written_variables.add(asname)

    def visit_Import(self, node):
        for alias in node.names:
            self.handle_import_alias(alias)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.handle_import_alias(alias)
    def visit_ListComp(self, node : ast.ListComp):
        self.not_track_write+=1
        self.visit(node.elt)
        for g in node.generators:
            self.visit(g)

        self.not_track_write-=1


tmp_function_counter = 0


def plain_function(body, input_vars, context: StageContext, lineno, col_offset):
    global tmp_function_counter
    tmp_function_counter += 1
    name = f"tmp_function_{tmp_function_counter}"
    args = ast.arguments(
        args=[ast.arg(arg=arg, annotation=None, lineno=lineno, col_offset=col_offset) for arg in input_vars],
        posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    fn = stage_function(ast.FunctionDef(name=name, args=args, body=body, lineno=lineno, col_offset=col_offset,
                                        decorator_list=[]), context.globals, nested=False, outer_context=context)
    context.block.append(fn)
    return ast.Name(id=name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)


def stage_tmp_function(body, input_vars, output_vars, context: StageContext, lineno, col_offset):
    global tmp_function_counter
    tmp_function_counter += 1
    name = f"tmp_function_{tmp_function_counter}"
    args = ast.arguments(
        args=[ast.arg(arg=arg, annotation=None, lineno=lineno, col_offset=col_offset) for arg in input_vars],
        posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    fn = stage_function(ast.FunctionDef(name=name, args=args, body=body, lineno=lineno, col_offset=col_offset,
                                        decorator_list=[]), context.globals, nested=True, outer_context=context)
    fn.body.append(ast.Return(
        value=ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                              output_vars], ctx=ast.Load(), lineno=lineno, col_offset=col_offset), lineno=lineno,
        col_offset=col_offset))
    context.block.append(fn)
    return ast.Name(id=name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)


class Target(abc.ABC):
    @abc.abstractmethod
    def assign(self, value, context: StageContext):
        pass

    @abc.abstractmethod
    def augassign(self, fn, context: StageContext):
        pass


class AttributeTarget(Target):
    def __init__(self, target, attr, lineno, col_offset):
        self.target = target
        self.attr = attr
        self.lineno = lineno
        self.col_offset = col_offset

    def assign(self, value, context: StageContext):
        context.block.append(ast.Expr(value=stage_context_call("set_attr", {
            "val": stage_expr(self.target, context),
            "attr": ast.Constant(value=self.attr, lineno=self.lineno, col_offset=self.col_offset),
            "value": value
        }, self.lineno, self.col_offset, context), lineno=self.lineno, col_offset=self.col_offset))

    def augassign(self, fn, context: StageContext):
        target_tmp_var = get_tmp_name()
        context.block.append(
            ast.Assign(
                targets=[ast.Name(id=target_tmp_var, ctx=ast.Store(), lineno=self.lineno, col_offset=self.col_offset)],
                value=stage_expr(self.target, context), lineno=self.lineno, col_offset=self.col_offset))
        loaded = stage_context_call("get_attr", {
            "val": ast.Name(id=target_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
            "attr": ast.Constant(value=self.attr, lineno=self.lineno, col_offset=self.col_offset),
        }, self.lineno, self.col_offset, context)
        context.block.append(ast.Expr(value=stage_context_call("set_attr", {
            "val": ast.Name(id=target_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
            "attr": ast.Constant(value=self.attr, lineno=self.lineno, col_offset=self.col_offset),
            "value": fn(loaded)
        }, self.lineno, self.col_offset, context), lineno=self.lineno, col_offset=self.col_offset))


class NameTarget(Target):
    def __init__(self, name, lineno, col_offset):
        self.name = name
        self.lineno = lineno
        self.col_offset = col_offset

    def assign(self, value, context: StageContext):
        context.block.append(ast.Assign(targets=[ast.Name(id=self.name, lineno=self.lineno,
                                                          col_offset=self.col_offset, ctx=ast.Store())], value=value,
                                        lineno=self.lineno,
                                        col_offset=self.col_offset))
        context.available_variables.add(self.name)

    def augassign(self, fn, context: StageContext):
        context.block.append(ast.Assign(
            targets=[ast.Name(id=self.name, lineno=self.lineno, col_offset=self.col_offset, ctx=ast.Store())],
            value=fn(ast.Name(id=self.name, lineno=self.lineno, col_offset=self.col_offset, ctx=ast.Load())),
            lineno=self.lineno, col_offset=self.col_offset))


class SubscriptTarget(Target):
    def __init__(self, target, slice, lineno, col_offset):
        self.target = target
        self.slice = slice
        self.lineno = lineno
        self.col_offset = col_offset

    def assign(self, value, context: StageContext):
        context.block.append(ast.Expr(value=stage_context_call("set_item", {
            "val": stage_expr(self.target, context),
            "item": stage_expr(self.slice, context),
            "value": value
        }, self.lineno, self.col_offset, context), lineno=self.lineno, col_offset=self.col_offset))

    def augassign(self, fn, context: StageContext):
        target_tmp_var = get_tmp_name()
        context.block.append(
            ast.Assign(
                targets=[ast.Name(id=target_tmp_var, ctx=ast.Store(), lineno=self.lineno, col_offset=self.col_offset)],
                value=stage_expr(self.target, context), lineno=self.lineno, col_offset=self.col_offset))
        slice_tmp_var = get_tmp_name()
        context.block.append(
            ast.Assign(
                targets=[ast.Name(id=slice_tmp_var, ctx=ast.Store(), lineno=self.lineno, col_offset=self.col_offset)],
                value=stage_expr(self.slice, context), lineno=self.lineno, col_offset=self.col_offset))
        loaded = stage_context_call("get_item", {
            "val": ast.Name(id=target_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
            "item": ast.Name(id=slice_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset)
        }, self.lineno, self.col_offset, context)
        context.block.append(ast.Expr(value=stage_context_call("set_item", {
            "val": ast.Name(id=target_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
            "item": ast.Name(id=slice_tmp_var, ctx=ast.Load(), lineno=self.lineno, col_offset=self.col_offset),
            "value": fn(loaded)
        }, self.lineno, self.col_offset, context), lineno=self.lineno, col_offset=self.col_offset))


class TupleTarget(Target):
    def __init__(self, children, lineno, col_offset):
        self.children = children
        self.lineno = lineno
        self.col_offset = col_offset

    def assign(self, value, context: StageContext):
        lineno = self.lineno
        col_offset = self.col_offset
        unpack_call = stage_context_call("unpack", {"val": value,
                                                    "num": ast.Constant(value=len(self.children), lineno=lineno,
                                                                        col_offset=col_offset)},
                                         lineno, col_offset, context)
        tmp_var = get_tmp_name()
        context.block.append(
            ast.Assign(targets=[ast.Name(id=tmp_var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                       value=unpack_call, lineno=lineno, col_offset=col_offset))
        for i, target in enumerate(self.children):
            unpacked_value = ast.Subscript(
                value=ast.Name(id=tmp_var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                slice=ast.Constant(value=i, lineno=lineno, col_offset=col_offset), ctx=ast.Load(),
                lineno=lineno, col_offset=col_offset)
            target.assign(unpacked_value, context)

    def augassign(self, fn, context: StageContext):
        raise NotImplementedError()


def createTarget(target):
    match target:
        case ast.Name(id=name, lineno=lineno, col_offset=col_offset):
            return NameTarget(name, lineno, col_offset)
        case ast.Attribute(value=val, attr=attr, lineno=lineno, col_offset=col_offset):
            return AttributeTarget(val, attr, lineno, col_offset)
        case ast.Subscript(value=val, slice=slice, lineno=lineno, col_offset=col_offset):
            return SubscriptTarget(val, slice, lineno, col_offset)
        case ast.Tuple(elts=elts, lineno=lineno, col_offset=col_offset):
            return TupleTarget([createTarget(elt) for elt in elts], lineno, col_offset)
        case _:
            raise NotImplementedError()


def _mark_assigned_then_tested(func):
    """`x = f(...)` directly followed by `if x:`, where x is read nowhere else in the function
    but inside that if's body: what f returned is looked at only for its truth value, and inside
    the body it is true -- so not None. The call is treated like `if f(...):` (`_hipy_truthy`,
    see Context._settle_none): a None it returns needs no CPython fallback. (stem's
    `attempt = step_2_helper(...)` / `if attempt: return attempt`.)"""
    for node in ast.walk(func):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for first, second in zip(stmts, stmts[1:]):
                match first, second:
                    case (ast.Assign(targets=[ast.Name(id=x)], value=ast.Call() as call),
                          ast.If(test=ast.Name(id=y)) as if_stmt) if x == y:
                        skip = set(if_stmt.body) | {if_stmt.test}
                        others = sum(1 for sub in _walk_skipping(func, skip)
                                     if isinstance(sub, ast.Name) and sub.id == x and isinstance(sub.ctx, ast.Load))
                        if others == 0:
                            call._hipy_truthy = True


def _walk_skipping(node, skip):
    """ast.walk, not entering the nodes in `skip`."""
    todo = [node]
    while todo:
        n = todo.pop()
        if n in skip:
            continue
        yield n
        todo.extend(ast.iter_child_nodes(n))


class _MarkTestedValues(ast.NodeVisitor):
    """Marks the expressions of which only the truth value is used: the condition of an
    if / while / conditional expression / comprehension filter / assert, the operand of `not`,
    and the operands of an `and` / `or` in such a place. For those, a BoolOp may produce a plain
    bool (`_hipy_bool_ctx`), and a call may return a None that is never looked at beyond being
    false (`_hipy_truthy`, see Context._settle_none). The same holds for every operand but the
    last of an `or` anywhere: `f() or x` uses what f returned only if it is true."""

    def _tested(self, node):
        if isinstance(node, ast.BoolOp):
            node._hipy_bool_ctx = True
            for v in node.values:
                self._tested(v)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self._tested(node.operand)
        elif isinstance(node, ast.Call):
            node._hipy_truthy = True

    def visit_If(self, node):
        self._tested(node.test)
        self.generic_visit(node)

    visit_While = visit_If
    visit_IfExp = visit_If
    visit_Assert = visit_If

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not):
            self._tested(node.operand)
        self.generic_visit(node)

    def visit_comprehension(self, node):
        for cond in node.ifs:
            self._tested(cond)
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        if isinstance(node.op, ast.Or):
            for v in node.values[:-1]:
                if isinstance(v, ast.Call):
                    v._hipy_truthy = True
        self.generic_visit(node)


# Generated code (hipy.speculative.compile_typed_multi) names a variable it assigns a call's
# result to and only ever returns with this prefix: the call counts as `return f(...)`.
RETURNED_PREFIX = "__hipy_returned"


def _mark_tail_call(value):
    # The call in `return f(...)`: its result leaves the function untouched. Context.perform_call
    # needs to know (see Context._settle_none); rewrite_loop_return marks the same call when it
    # turns the return into an assignment.
    if isinstance(value, ast.Call):
        value._hipy_tail = True


def stage_stmt(stmt, context: StageContext):
    global lambda_fn_counter
    match stmt:
        case ast.Expr(value=expr, lineno=lineno, col_offset=col_offset):
            context.block.append(ast.Expr(value=stage_expr(expr, context), lineno=lineno, col_offset=col_offset))
        case ast.Assign(targets=[target], value=value, lineno=lineno, col_offset=col_offset):
            if isinstance(target, ast.Name) and target.id.startswith(RETURNED_PREFIX):
                # a variable generated code only ever returns (hipy.speculative's dispatchers):
                # the call's result leaves the function as is, as in `return f(...)`
                _mark_tail_call(value)
            createTarget(target).assign(stage_expr(value, context), context)
        case ast.AnnAssign(target=target, value=value, lineno=lineno, col_offset=col_offset):
            createTarget(target).assign(stage_expr(value, context), context)
        case ast.AugAssign(target=target, op=op, value=value, lineno=lineno, col_offset=col_offset):

            left_method, right_method = get_binop_methods(op)
            createTarget(target).augassign(lambda x: stage_context_call("perform_augop", {
                "left": x,
                "right": stage_expr(value, context),
                "aug_method": ast.Constant(value=get_aug_method(op), lineno=lineno, col_offset=col_offset),
                "left_method": ast.Constant(value=left_method, lineno=lineno, col_offset=col_offset),
                "right_method": ast.Constant(value=right_method, lineno=lineno, col_offset=col_offset),
            }, lineno, col_offset, context), context)

        case ast.If(test=test, body=body, orelse=orelse, lineno=lineno, col_offset=col_offset):
            available_variables = context.available_variables
            body_analyzer = VariableAnalyzer()
            else_analyzer = VariableAnalyzer()
            for body_stmt in body:
                body_analyzer.visit(body_stmt)
            for else_stmt in orelse:
                else_analyzer.visit(else_stmt)
            changed_if = body_analyzer.written_variables.intersection(available_variables)
            new_if = body_analyzer.written_variables - available_variables
            changed_else = else_analyzer.written_variables.intersection(available_variables)
            new_else = else_analyzer.written_variables - available_variables
            changed_variables = sorted(changed_if.union(changed_else).union(new_if.intersection(new_else)))
            required_variables = list(
                (body_analyzer.read_variables.union(else_analyzer.read_variables)).intersection(available_variables))
            required_variables += [x for x in changed_variables if
                                   x not in required_variables and x in available_variables]

            if_fn = stage_tmp_function(body, required_variables, changed_variables, context, lineno, col_offset)
            else_fn = stage_tmp_function(orelse, required_variables, changed_variables, context, lineno, col_offset)
            raw_res = stage_context_call("_if", {
                "cond": stage_expr(test, context), "bodyfn": if_fn, "elsefn": else_fn, "inputs": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                          required_variables],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
            }, lineno, col_offset, context)
            assignment = ast.Assign(
                targets=[ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset) for var
                                         in changed_variables], ctx=ast.Store(), lineno=lineno,
                                   col_offset=col_offset)], value=raw_res, lineno=lineno,
                col_offset=col_offset)
            early_return_val = ast.Attribute(
                value=ast.Name(id='e', ctx=ast.Load(), lineno=lineno, col_offset=col_offset), attr='val',
                ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
            if context.nested:
                early_return = ast.Expr(value=stage_context_call("early_return", {"val": early_return_val}, lineno,
                                                                 col_offset, context), lineno=lineno,
                                        col_offset=col_offset)
            else:
                early_return = ast.Return(value=early_return_val, lineno=lineno, col_offset=col_offset)
            context.block.append(
                ast.Try(body=[assignment], handlers=[
                    ast.ExceptHandler(
                        type=ast.Attribute(
                            ast.Name(id='_context', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                            attr='EarlyReturn', ctx=ast.Load(), lineno=lineno, col_offset=col_offset), name='e',
                        body=[early_return], lineno=lineno, col_offset=col_offset)], orelse=[], finalbody=[],
                        lineno=lineno, col_offset=col_offset)
            )
        case ast.Return(value=value, lineno=lineno, col_offset=col_offset):
            _mark_tail_call(value)
            if context.nested:
                if value is None:
                    value = ast.Constant(value=None, lineno=lineno, col_offset=col_offset)
                context.block.append(
                    ast.Expr(value=stage_context_call("early_return", {"val": stage_expr(value, context)}, lineno,
                                                      col_offset, context), lineno=lineno, col_offset=col_offset))
            else:
                context.block.append(ast.Return(value=stage_expr(value, context), lineno=lineno, col_offset=col_offset))
        case ast.While(test=test, body=body, orelse=[], lineno=lineno, col_offset=col_offset):

            available_variables = context.available_variables
            body_analyzer = VariableAnalyzer()
            for body_stmt in body:
                body_analyzer.visit(body_stmt)
            body_analyzer.visit(test)
            changed_variables = body_analyzer.written_variables.intersection(available_variables)
            read_variables = body_analyzer.read_variables.intersection(available_variables)
            # (sorted: a set's order follows the process's string hashing, and the generated code with it)
            read_only_inputs = sorted(read_variables - changed_variables)
            iter_vals = sorted(changed_variables)
            changed_variables = iter_vals       # (the loop function returns them in this order too)
            required_variables = read_only_inputs + iter_vals
            body_fn = stage_tmp_function(body, required_variables, changed_variables, context, lineno, col_offset)
            test_fn = plain_function([ast.Return(test, lineno=lineno, col_offset=col_offset)], required_variables,
                                     context, lineno, col_offset)
            raw_res = stage_context_call("_while", {
                "cond": test_fn,
                "body": body_fn,
                "read_only_inputs": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                          read_only_inputs],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "iter_vals": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in iter_vals],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
            }, lineno, col_offset, context)
            assignment = ast.Assign(
                targets=[ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset) for var
                                         in changed_variables], ctx=ast.Store(), lineno=lineno,
                                   col_offset=col_offset)], value=raw_res, lineno=lineno,
                col_offset=col_offset)
            context.block.append(assignment)
        case ast.For(target=target, iter=over, body=body, orelse=[], lineno=lineno,
                     col_offset=col_offset):

            if getattr(stmt, "_hipy_seed_target", False) and isinstance(target, ast.Name) \
                    and target.id not in context.available_variables:
                # (Python's loop variable outlives the loop, and this one is read after it: the
                # loop carries it out, as it does for a name defined before the loop -- here defined
                # first as a value of the element type that no one reads before the loop binds it;
                # the iterable evaluated once, into a variable)
                over_name = get_tmp_name()
                stage_stmt(ast.Assign(targets=[ast.Name(id=over_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                                      value=over, lineno=lineno, col_offset=col_offset), context)
                over = ast.Name(id=over_name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
                seed = stage_context_call("loop_seed", {"over": stage_expr(over, context)}, lineno, col_offset, context)
                context.block.append(ast.Assign(targets=[ast.Name(id=target.id, ctx=ast.Store(), lineno=lineno,
                                                                  col_offset=col_offset)],
                                                value=seed, lineno=lineno, col_offset=col_offset))
                context.available_variables.add(target.id)

            available_variables = context.available_variables
            body_analyzer = VariableAnalyzer()
            for body_stmt in body:
                body_analyzer.visit(body_stmt)
            # (the loop variable too: after the loop it holds the last element bound, or the one
            # the loop stopped at, as in Python)
            target_names = {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
            changed_variables = (body_analyzer.written_variables | target_names).intersection(available_variables)
            read_variables = body_analyzer.read_variables.intersection(available_variables)
            # (sorted: a set's order follows the process's string hashing, and the generated code with it)
            read_only_inputs = sorted(read_variables - changed_variables)
            iter_vals = sorted(changed_variables)
            changed_variables = iter_vals       # (the loop function returns them in this order too)
            required_variables = read_only_inputs + iter_vals
            targetname = get_tmp_name()
            bind_target = ast.Assign(targets=[target],
                                     value=ast.Name(id=targetname, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                                     lineno=lineno, col_offset=col_offset)
            break_var = getattr(stmt, "_hipy_break_var", None)
            stop_unless = None
            if break_var is not None and len(body) == 1 and isinstance(body[0], ast.If) and break_var in iter_vals:
                # (rewrite_loop_break: the body is `if <break_var>: ...`.) After a break, Python does not
                # bind the loop variable again, so the binding goes inside that guard; and the loop
                # can stop as soon as the flag is false.
                guard = body[0]
                body = [ast.If(test=guard.test, body=[bind_target] + guard.body, orelse=guard.orelse,
                               lineno=guard.lineno, col_offset=guard.col_offset)]
                stop_unless = iter_vals.index(break_var)
            else:
                body = [bind_target] + body
            body_fn = stage_tmp_function(body, required_variables + [targetname], changed_variables, context, lineno,
                                         col_offset)
            raw_res = stage_context_call("_for", {
                "over": stage_expr(over, context),
                "target": ast.Constant(value=targetname, lineno=lineno, col_offset=col_offset),
                "body": body_fn,
                "read_only_inputs": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                          read_only_inputs],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "iter_vals": ast.List(
                    elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in iter_vals],
                    ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "stop_unless": ast.Constant(value=stop_unless, lineno=lineno, col_offset=col_offset),
            }, lineno, col_offset, context)
            assignment = ast.Assign(
                targets=[ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset) for var
                                         in changed_variables], ctx=ast.Store(), lineno=lineno,
                                   col_offset=col_offset)], value=raw_res, lineno=lineno,
                col_offset=col_offset)
            context.block.append(assignment)

        case ast.Try(body=body, handlers=[ast.ExceptHandler(type=None, name=None, body=except_body)]):
            lineno = 0
            col_offset = 0
            available_variables = context.available_variables
            body_analyzer = VariableAnalyzer()
            else_analyzer = VariableAnalyzer()
            for body_stmt in body:
                body_analyzer.visit(body_stmt)
            for except_stmt in except_body:
                else_analyzer.visit(except_stmt)
            changed_try = body_analyzer.written_variables.intersection(available_variables)
            new_try = body_analyzer.written_variables - available_variables
            changed_except = else_analyzer.written_variables.intersection(available_variables)
            new_except = else_analyzer.written_variables - available_variables
            changed_variables = sorted(changed_try.union(changed_except).union(new_try.intersection(new_except)))
            try_binder = BindFreeVars(available_variables, new_try, lineno, col_offset)
            except_binder = BindFreeVars(available_variables, new_except, lineno, col_offset)

            explicit_try_body = list(map(lambda n: try_binder.visit(n), body))
            explicit_except_body = list(map(lambda n: except_binder.visit(n), except_body))
            lambda_fn_counter += 1
            lambda_funcname_try = f"__hipy_lambda_try{lambda_fn_counter}"
            lambda_funcname_except = f"__hipy_lambda_except{lambda_fn_counter}"
            # explicit_args.kwonlyargs.append(ast.arg(arg="__closure__", annotation=None, lineno=lineno, col_offset=col_offset))
            # explicit_args.kw_defaults.append(ast.Constant(value=None, lineno=lineno, col_offset=col_offset))
            try_funcdef = ast.FunctionDef(name=lambda_funcname_try,
                                          args=ast.arguments(args=[], posonlyargs=[], vararg=None, kwonlyargs=[
                                              ast.arg(arg="__closure__", annotation=None, lineno=lineno,
                                                      col_offset=col_offset)], kw_defaults=[
                                              ast.Constant(value=None, lineno=lineno, col_offset=col_offset)],
                                                             kwarg=None, defaults=[]), body=explicit_try_body,
                                          lineno=lineno,
                                          col_offset=col_offset, decorator_list=[])
            try_funcdef_staged = stage_function(try_funcdef, context.globals, nested=True, outer_context=context)
            try_funcdef_staged.body.append(ast.Return(
                value=ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                                      changed_variables], ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                lineno=lineno,
                col_offset=col_offset))
            context.block.append(try_funcdef_staged)
            except_funcdef = ast.FunctionDef(name=lambda_funcname_except,
                                             args=ast.arguments(args=[], posonlyargs=[], vararg=None, kwonlyargs=[
                                                 ast.arg(arg="__closure__", annotation=None, lineno=lineno,
                                                         col_offset=col_offset)], kw_defaults=[
                                                 ast.Constant(value=None, lineno=lineno, col_offset=col_offset)],
                                                                kwarg=None, defaults=[]), body=explicit_except_body,
                                             lineno=lineno,
                                             col_offset=col_offset, decorator_list=[])
            except_funcdef_staged = stage_function(except_funcdef, context.globals, nested=True, outer_context=context)
            except_funcdef_staged.body.append(ast.Return(
                value=ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                                      changed_variables], ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                lineno=lineno,
                col_offset=col_offset))
            context.block.append(except_funcdef_staged)
            try_closure_var_list = list(try_binder.ids)
            try_closure_obj = ast.Dict(
                keys=[ast.Constant(value=var, lineno=lineno, col_offset=col_offset) for var in try_closure_var_list],
                values=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                        try_closure_var_list], lineno=lineno, col_offset=col_offset)
            except_closure_var_list = list(except_binder.ids)
            except_closure_obj = ast.Dict(
                keys=[ast.Constant(value=var, lineno=lineno, col_offset=col_offset) for var in except_closure_var_list],
                values=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                        except_closure_var_list], lineno=lineno, col_offset=col_offset)
            raw_res = stage_context_call("_try", {
                "tryfn": ast.Name(id=lambda_funcname_try, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "exceptfn": ast.Name(id=lambda_funcname_except, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "try_closure": try_closure_obj,
                "except_closure": except_closure_obj,
            }, lineno, col_offset, context)
            assignment = ast.Assign(
                targets=[ast.Tuple(elts=[ast.Name(id=var, ctx=ast.Store(), lineno=lineno, col_offset=col_offset) for var
                                         in changed_variables], ctx=ast.Store(), lineno=lineno,
                                   col_offset=col_offset)], value=raw_res, lineno=lineno,
                col_offset=col_offset)
            early_return_val = ast.Attribute(
                value=ast.Name(id='e', ctx=ast.Load(), lineno=lineno, col_offset=col_offset), attr='val',
                ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
            if context.nested:
                early_return = ast.Expr(value=stage_context_call("early_return", {"val": early_return_val}, lineno,
                                                                 col_offset, context), lineno=lineno,
                                        col_offset=col_offset)
            else:
                early_return = ast.Return(value=early_return_val, lineno=lineno, col_offset=col_offset)
            context.block.append(
                ast.Try(body=[assignment], handlers=[
                    ast.ExceptHandler(
                        type=ast.Attribute(
                            ast.Name(id='_context', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                            attr='EarlyReturn', ctx=ast.Load(), lineno=lineno, col_offset=col_offset), name='e',
                        body=[early_return], lineno=lineno, col_offset=col_offset)], orelse=[], finalbody=[],
                        lineno=lineno, col_offset=col_offset)
            )

        case ast.Continue():
            # By the time a bare `continue` reaches here, rewrite_loop_break /
            # rewrite_continue_in_loop_body have already converted every
            # continue that has real code *after* it (within its own
            # immediate block) into proper nested if/else form -- the only
            # ones left are trailing, i.e. genuinely the last statement in
            # whatever block they're in, with nothing left to skip. That
            # can still be true even when the block that continue ends up
            # in was hoisted into a synthesized if/else's `orelse` (which
            # then gets staged as its own independent function body,
            # outside the lexical for/while node rewrite_loop_break
            # revisits) -- so staging nothing for it here is correct
            # regardless of how it got here.
            pass

        case ast.Pass():
            context.block.append(stmt)

        case ast.FunctionDef(name=name, args=args, body=body, decorator_list=decorators, returns=returns, lineno=lineno,
                             col_offset=col_offset):
            available_variables = context.available_variables
            lambda_arg_names = [arg.arg for arg in args.args]  # todo: handle other types of args

            binder = BindFreeVars(available_variables, lambda_arg_names, lineno, col_offset)
            implicit_closure_body = copy.deepcopy(body)
            explicit_closure_body = list(map(lambda n: binder.visit(n), body))

            lambda_fn_counter += 1
            lambda_funcname = f"__hipy_lambda_fn{lambda_fn_counter}"
            lambda_funcname_explicit = f"__hipy_lambda_fn_explicit{lambda_fn_counter}"
            lambda_funcname_explicit_staged = f"__hipy_lambda_fn_explicit_staged{lambda_fn_counter}"
            explicit_args = copy.deepcopy(args)
            explicit_args.kwonlyargs.append(
                ast.arg(arg="__closure__", annotation=None, lineno=lineno, col_offset=col_offset))
            explicit_args.kw_defaults.append(ast.Constant(value=None, lineno=lineno, col_offset=col_offset))

            explicit_funcdef = ast.FunctionDef(name=lambda_funcname_explicit, args=explicit_args,
                                               body=explicit_closure_body,
                                               lineno=lineno, col_offset=col_offset, decorator_list=[])
            explicit_staged_funcdef = ast.FunctionDef(name=lambda_funcname_explicit_staged, args=explicit_args,
                                                      body=explicit_closure_body,
                                                      lineno=lineno, col_offset=col_offset, decorator_list=[])

            staged_funcdef = ast.FunctionDef(name=lambda_funcname, args=args,
                                             body=implicit_closure_body,
                                             lineno=lineno, col_offset=col_offset, decorator_list=[])
            staged_funcdef = stage_function(staged_funcdef, context.globals, nested=False, outer_context=context)
            explicit_staged_funcdef = stage_function(explicit_staged_funcdef, context.globals, nested=False,
                                                     outer_context=context)
            context.block.append(explicit_staged_funcdef)
            context.block.append(staged_funcdef)
            closure_var_list = list(binder.ids)
            closure_obj = ast.Dict(
                keys=[ast.Constant(value=var, lineno=lineno, col_offset=col_offset) for var in closure_var_list],
                values=[ast.Name(id=var, ctx=ast.Load(), lineno=lineno, col_offset=col_offset) for var in
                        closure_var_list], lineno=lineno, col_offset=col_offset)

            explicit_staged_funcref = ast.Name(id=lambda_funcname_explicit_staged, ctx=ast.Load(), lineno=lineno,
                                               col_offset=col_offset)
            bind_python_lambda = ast.Lambda(
                args=ast.arguments(
                    args=[ast.arg(arg='__hipy_fn__', annotation=None, lineno=lineno, col_offset=col_offset)],
                    posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                body=ast.Call(func=ast.Name(id='__hipy_fn__', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                              args=[closure_obj,
                                    ast.Constant(value=ast.unparse(explicit_funcdef), lineno=lineno,
                                                 col_offset=col_offset),
                                    ast.Constant(value=lambda_funcname_explicit, lineno=lineno, col_offset=col_offset)],
                              keywords=[],
                              lineno=lineno, col_offset=col_offset), lineno=lineno,
                col_offset=col_offset)
            bind_staged_lambda = ast.Lambda(
                args=ast.arguments(
                    args=[ast.arg(arg='__hipy_fn__', annotation=None, lineno=lineno, col_offset=col_offset)],
                    posonlyargs=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                body=ast.Call(func=ast.Name(id='__hipy_fn__', ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                              args=[closure_obj, explicit_staged_funcref], keywords=[], lineno=lineno,
                              col_offset=col_offset),
                lineno=lineno,
                col_offset=col_offset)
            lambda_val = stage_context_call("create_lambda", {
                "staged": ast.Name(id=lambda_funcname, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                "bind_python": bind_python_lambda,
                "bind_staged": bind_staged_lambda}, lineno, col_offset, context)
            context.block.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store(), lineno=lineno,
                                                              col_offset=col_offset)], value=lambda_val, lineno=lineno,
                                            col_offset=col_offset))
            context.available_variables.add(name)
        case ast.Import(names=names) if all(not a.name.startswith("_") for a in names):
            # `import m` / `import m as n` inside a function (addnoise's `import random`): the
            # name is bound to the module, as a module-level import would bind it -- a module is
            # the same object wherever it is imported, and HiPy resolves module names through the
            # function's globals (its own counterpart where it has one, e.g. hipy/lib/random.py).
            import importlib
            for a in names:
                bound = a.asname or a.name.split(".")[0]
                context.globals[bound] = importlib.import_module(a.name if a.asname else a.name.split(".")[0])
        case _:
            print("unhandled stmt", type(stmt))
            raise NotImplementedError()


def stage_block(block, context: StageContext):
    for stmt in block:
        stage_stmt(stmt, context)


def _block_always_returns(stmts):
    """Conservative check: does executing this list of statements to
    completion guarantee a return (or raise) has already happened, i.e.
    is anything physically after this block unreachable? More general
    than checking whether the literal last statement is `return X` --
    also recognizes e.g. an if/else where *both* branches return, or a
    try/except where both sides do, as a block's own last statement.
    Used only to decide where rewrite_if_return needs to synthesize/absorb
    an else, not for any kind of dead-code elimination.
    """
    return bool(stmts) and _stmt_always_returns(stmts[-1])


def _stmt_always_returns(stmt):
    match stmt:
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=body, orelse=orelse):
            if not _block_always_returns(body):
                return False
            if not orelse:
                # rewrite_if_return will force this into always-returning
                # shape anyway (synthesizing an implicit `else: return
                # None`, or absorbing whatever follows, once this if's own
                # body gets processed as its own scope) -- so treat it as
                # such now, rather than only after that's happened. Safe
                # because any loop-embedded `if cond: return X` has
                # already been rewritten away by rewrite_loop_return by
                # the time this runs (rewrite_func runs it first), so this
                # is never mistaken for "falls through to the next loop
                # iteration".
                return True
            return _block_always_returns(orelse)
        case ast.Try(body=body, handlers=[ast.ExceptHandler(body=except_body)], orelse=[], finalbody=[]):
            return _block_always_returns(body) and _block_always_returns(except_body)
        case ast.With(body=body):
            return _block_always_returns(body)
        case _:
            return False


def _contains_return(stmts):
    """Is there a `return` anywhere in these statements that belongs to this function -- nested
    through if / try / with, but not inside a nested def or lambda (their own function). Loops
    are not looked into either: rewrite_loop_return has already moved their returns out."""
    for stmt in stmts:
        match stmt:
            case ast.Return():
                return True
            case ast.If(body=body, orelse=orelse):
                if _contains_return(body) or _contains_return(orelse):
                    return True
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                if _contains_return(body) or _contains_return(orelse) or _contains_return(finalbody) \
                        or any(_contains_return(h.body) for h in handlers):
                    return True
            case ast.With(body=body):
                if _contains_return(body):
                    return True
    return False


def _surely_returns(stmts):
    """Does every path through these statements end in a return (or raise)? Unlike
    _block_always_returns above, an `if` without an else does not count."""
    if not stmts:
        return False
    match stmts[-1]:
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=body, orelse=orelse):
            return _surely_returns(body) and _surely_returns(orelse)
        case ast.Try(body=body, handlers=[ast.ExceptHandler(body=except_body)], orelse=[], finalbody=[]):
            return _surely_returns(body) and _surely_returns(except_body)
        case ast.With(body=body):
            return _surely_returns(body)
    return False


def _return_none(lineno, col_offset):
    return ast.Return(value=None, lineno=lineno, col_offset=col_offset)


def rewrite_if_return(body):
    """Makes every `return` the last thing on its path, by moving what follows an `if` into it.

    The tracer cannot leave a function from the middle of a block: Context._if needs either
    both branches of an if to return or neither. So wherever an if (or one of the ifs nested in
    its branches) returns on some path, the statements after it are appended to every branch
    that can still fall through -- a copy for each such place -- and what was

        if a:                       becomes         if a:
            if b:                                       if b:
                return X                                    return X
            c()                                         else:
        d()                                                 c()
        return Y                                            d()
                                                            return Y
                                                    else:
                                                        d()
                                                        return Y

    The same statements, executed under the same conditions; only their position changed. The
    common guard clause (`if c: return X` followed by the rest of the function) is the simplest
    instance. Falling off the end of the function returns None, as in Python.

    A try/except is a different matter: code moved into it would run under its handler. So a
    try that returns on some path and can also continue past itself is only accepted when
    nothing follows it (then continuing means returning None); otherwise it is refused here,
    at compile time, rather than compiled into something that returns too early.
    """
    return _close_returns(body, None)


def _close_returns(stmts, tail):
    """`tail`: what runs after `stmts` (already closed, ends in a return) when this block was
    entered because an enclosing if returns somewhere; None for a block nothing was moved
    into -- its fall-through is left alone unless one of its own statements returns."""
    for i, stmt in enumerate(stmts):
        match stmt:
            case ast.If(test=test, body=if_body, orelse=orelse, lineno=lineno, col_offset=col_offset) \
                    if _contains_return(if_body) or _contains_return(orelse):
                rest = _close_returns(stmts[i + 1:], tail)
                if not _surely_returns(rest):
                    rest = rest + [_return_none(lineno, col_offset)]
                return stmts[:i] + [ast.If(test=test, body=_close_returns(if_body, rest),
                                           orelse=_close_returns(orelse, rest),
                                           lineno=lineno, col_offset=col_offset)]
            case ast.Try(body=try_body, handlers=[ast.ExceptHandler(body=except_body) as handler], orelse=[],
                         finalbody=[], lineno=lineno, col_offset=col_offset) \
                    if _contains_return(try_body) or _contains_return(except_body):
                both_return = _surely_returns(try_body) and _surely_returns(except_body)
                # (nothing after the try, here or in an enclosing block: continuing past it
                # means falling off the end of the function, i.e. `return None`)
                last_statement = i == len(stmts) - 1 and tail is None
                if not both_return and not last_statement:
                    if _contains_return(try_body) and _contains_return(except_body):
                        raise NotImplementedError(
                            "a try/except that returns on some paths and continues past itself on others, "
                            "followed by more code: return from every path of both the try and the except "
                            "body, or move the code that follows into them")
                    continue    # one side never returns: Context._try reports it ("early return in only one branch")
                end = [_return_none(lineno, col_offset)]
                new_handler = ast.ExceptHandler(type=handler.type, name=handler.name,
                                                body=_close_returns(except_body, end),
                                                lineno=handler.lineno, col_offset=handler.col_offset)
                return stmts[:i] + [ast.Try(body=_close_returns(try_body, end), handlers=[new_handler], orelse=[],
                                            finalbody=[], lineno=lineno, col_offset=col_offset)]
    if tail is None or _surely_returns(stmts):
        return stmts
    return stmts + copy.deepcopy(tail)


def flatten(l):
    r = []
    for i in l:
        if isinstance(i, list):
            r += flatten(i)
        else:
            r.append(i)

    return r


def rewrite_continue_in_loop_body(body):
    """Rewrites trailing `continue` statements (in an if with no else)
    into proper nested if/else form, the same way rewrite_if_return does
    for trailing returns. Recurses into nested if-bodies (but stops at a
    further-nested loop or function def, which have their own
    continue/return scope) because a single loop iteration can end up
    with several, differently-nested continues -- e.g. rewrite_loop_break
    converting multiple break statements (including ones rewrite_loop_return
    synthesizes from returns at different nesting depths within the same
    iteration) each produces its own continue, and a single top-level-only
    pass would miss the ones nested inside an inner if.
    """
    res_body = []
    for stmt in reversed(body):
        match stmt:
            case ast.For() | ast.While() | ast.FunctionDef():
                res_body = [stmt] + res_body
            case ast.If(test=test, body=ifBody, orelse=orelse, lineno=lineno, col_offset=col_offset):
                ifBody = rewrite_continue_in_loop_body(ifBody)
                orelse = rewrite_continue_in_loop_body(orelse)
                if not orelse and ifBody and isinstance(ifBody[-1], ast.Continue):
                    res_body = [
                        ast.If(test=test, body=ifBody[:-1], orelse=res_body, lineno=lineno, col_offset=col_offset)]
                else:
                    res_body = [ast.If(test=test, body=ifBody, orelse=orelse, lineno=lineno,
                                       col_offset=col_offset)] + res_body
            case _:
                res_body = [stmt] + res_body
    return res_body


def rewrite_loop_break(body):
    break_vars = 0

    class RewriteBreakInLoop(ast.NodeTransformer):
        def __init__(self):
            nonlocal break_vars
            super().__init__()
            self.variable_name = f"break_var_{break_vars}"
            break_vars += 1
            self.rewrote = False

        def visit_For(self, node):
            return node

        def visit_While(self, node):
            return node

        def visit_Break(self, node):
            self.rewrote = True
            return [
                ast.Assign(targets=[
                    ast.Name(id=self.variable_name, ctx=ast.Store(), lineno=node.lineno, col_offset=node.col_offset)],
                    value=ast.Constant(value=False, lineno=node.lineno, col_offset=node.col_offset),
                    lineno=node.lineno, col_offset=node.col_offset),
                ast.Continue(lineno=node.lineno, col_offset=node.col_offset)
            ]

    class RewriteLoopWithBreak(ast.NodeTransformer):
        def visit_For(self, node):
            rewriter = RewriteBreakInLoop()
            new_body = []
            for stmt in node.body:
                rewritten = rewriter.visit(stmt)
                match rewritten:
                    case list():
                        new_body += rewritten
                    case None:
                        pass
                    case _:
                        new_body.append(rewritten)

            if rewriter.rewrote:
                new_body = rewrite_continue_in_loop_body(new_body)
                encapsulated = ast.If(test=ast.Name(id=rewriter.variable_name, ctx=ast.Load(), lineno=node.lineno,
                                                    col_offset=node.col_offset), body=new_body, orelse=[],
                                      lineno=node.lineno, col_offset=node.col_offset)
                loop = ast.For(target=node.target, iter=node.iter, body=[encapsulated], orelse=node.orelse,
                               lineno=node.lineno, col_offset=node.col_offset)
                # The loop keeps going while this flag is true: stage_stmt hands it to Context._for,
                # which lets the backend leave the loop as soon as it is false, instead of running
                # the (now empty) body for every remaining element.
                loop._hipy_break_var = rewriter.variable_name
                return [
                    ast.Assign(targets=[ast.Name(id=rewriter.variable_name, ctx=ast.Store(), lineno=node.lineno,
                                                 col_offset=node.col_offset)],
                               value=ast.Constant(value=True, lineno=node.lineno, col_offset=node.col_offset),
                               lineno=node.lineno, col_offset=node.col_offset),
                    loop
                ]
            else:
                return node

    rewriter = RewriteLoopWithBreak()
    return flatten([rewriter.visit(stmt) for stmt in body])


def rewrite_loop_if_continue(body):
    class RewriteLoopIfContinue(ast.NodeTransformer):

        def visit_For(self, node):
            node.body = rewrite_continue_in_loop_body(node.body)
            return node

    rewriter = RewriteLoopIfContinue()
    return [rewriter.visit(stmt) for stmt in body]


def _collect_stored_names(stmts):
    """Names assigned (Store context) anywhere in these statements, not
    crossing into a nested loop/def (their own separate scope). Used to
    tell which names are safe to reference, before a loop even starts, as
    an already-bound placeholder of the "right" type -- see handle_loop's
    use of this below.
    """
    names = set()

    class Collector(ast.NodeVisitor):
        def visit_For(self, node):
            self.visit(node.target)
            # deliberately does not descend into the loop's own body --
            # a nested loop is its own scope, handled by its own,
            # separate rewrite_loop_return pass when it gets staged

        def visit_While(self, node):
            pass

        def visit_FunctionDef(self, node):
            pass

        def visit_Lambda(self, node):
            pass

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                names.add(node.id)

        def visit_ExceptHandler(self, node):
            if node.name:
                names.add(node.name)
            self.generic_visit(node)

    collector = Collector()
    for stmt in stmts:
        collector.visit(stmt)
    return names


def rewrite_loop_return(body):
    """Hoists `return` statements found anywhere inside a for/while loop's
    body (nested arbitrarily deep through if/try, but not into a
    further-nested loop or function def -- each of those has its own
    return/break scope, left untouched here and handled by their own,
    separate pass when *they* get staged) out of the loop, turning

        for x in xs:
            if cond:
                return EXPR
            ...
        after()

    into the semantically equivalent

        return_var_N = False
        return_val_N = <placeholder, see below>
        for x in xs:
            if cond:
                return_val_N = EXPR
                return_var_N = True
                break
            ...
        if return_var_N:
            return return_val_N
        after()

    This deliberately reuses two pieces of *already-correct* machinery
    rather than inventing new runtime semantics: the synthesized `break`
    is handled by rewrite_loop_break (which runs right after this in
    rewrite_func) exactly like a break the user wrote themselves; the
    synthesized `if return_var_N: return return_val_N` right after the
    loop is an ordinary guard clause, handled by rewrite_if_return the
    same way any other early return is.

    Without this, a return nested inside a loop hits Context._if's "early
    return in only one branch" limitation: the loop-body statement
    containing it has nothing following it *within that same block* for
    the ordinary guard-clause handling to absorb into an else -- the
    asymmetry is really "stop the whole loop" vs "keep iterating", not a
    same-block sequencing question, so it needs this loop-level rewrite
    instead.

    The placeholder matters more than it looks: return_val_N needs *some*
    value before the loop starts, for the same reason every "changed
    variable" does in this tracer -- Context._if merges a variable's type
    across both branches of every if it stages, including the synthetic
    "matched this iteration" vs "didn't match, still whatever it was
    before" branch created here. HiPy has no dedicated NoneType -- a
    literal `None` stages as the generic opaque/boxed object type -- so
    initializing return_val_N = None would make that its type *before*
    the loop, and merging that against the real (e.g. str) return value
    permanently widens return_val_N to an opaque boxed object for the
    rest of the function, silently breaking anything downstream that
    needs a real value of the proper type (observed via stem.py's
    step_1c: word ended up boxed, and word[-2] on a boxed value isn't a
    real str any more). So instead, prefer initializing it from a bare
    name already being returned somewhere in the loop (e.g. `return
    word`) that isn't itself assigned anywhere inside the loop -- such a
    name is guaranteed already bound, before the loop, with the correct
    type, since it has to come from an enclosing scope. Only when no such
    name exists does this fall back to the (occasionally
    object-widening) None placeholder.
    """
    return_vars = 0

    class RewriteReturnInLoop(ast.NodeTransformer):
        def __init__(self):
            nonlocal return_vars
            super().__init__()
            self.flag_name = f"return_var_{return_vars}"
            self.val_name = f"return_val_{return_vars}"
            return_vars += 1
            self.rewrote = False
            self.name_candidates = []

        def visit_For(self, node):
            return node

        def visit_While(self, node):
            return node

        def visit_FunctionDef(self, node):
            return node

        def visit_Lambda(self, node):
            return node

        def visit_Return(self, node):
            self.rewrote = True
            lineno, col_offset = node.lineno, node.col_offset
            value = node.value if node.value is not None else ast.Constant(value=None, lineno=lineno,
                                                                            col_offset=col_offset)
            if isinstance(value, ast.Name):
                self.name_candidates.append(value.id)
            _mark_tail_call(value)
            return [
                ast.Assign(
                    targets=[ast.Name(id=self.val_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                    value=value, lineno=lineno, col_offset=col_offset),
                ast.Assign(
                    targets=[ast.Name(id=self.flag_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                    value=ast.Constant(value=True, lineno=lineno, col_offset=col_offset),
                    lineno=lineno, col_offset=col_offset),
                ast.Break(lineno=lineno, col_offset=col_offset),
            ]

    def handle_loop(node):
        # (the loop's own target is assigned by the loop: `for x in xs: return x` must not use
        # `x` before the loop either)
        stored_names = _collect_stored_names(node.body) | {
            n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)} if isinstance(node, ast.For) \
            else _collect_stored_names(node.body)
        rewriter = RewriteReturnInLoop()
        new_body = []
        for stmt in node.body:
            rewritten = rewriter.visit(stmt)
            match rewritten:
                case list():
                    new_body += rewritten
                case None:
                    pass
                case _:
                    new_body.append(rewritten)
        node.body = new_body
        if not rewriter.rewrote:
            return node
        lineno, col_offset = node.lineno, node.col_offset
        safe_candidates = [n for n in rewriter.name_candidates if n not in stored_names]
        init_value = (ast.Name(id=safe_candidates[0], ctx=ast.Load(), lineno=lineno, col_offset=col_offset)
                      if safe_candidates
                      else ast.Constant(value=Ellipsis, lineno=lineno, col_offset=col_offset))   # an unobserved None, see VoidValue.__merge__
        return [
            ast.Assign(
                targets=[ast.Name(id=rewriter.flag_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                value=ast.Constant(value=False, lineno=lineno, col_offset=col_offset),
                lineno=lineno, col_offset=col_offset),
            ast.Assign(
                targets=[ast.Name(id=rewriter.val_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                value=init_value,
                lineno=lineno, col_offset=col_offset),
            node,
            ast.If(test=ast.Name(id=rewriter.flag_name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                  body=[ast.Return(
                      value=ast.Name(id=rewriter.val_name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                      lineno=lineno, col_offset=col_offset)],
                  orelse=[], lineno=lineno, col_offset=col_offset),
        ]

    class RewriteLoopWithReturn(ast.NodeTransformer):
        def visit_For(self, node):
            return handle_loop(node)

        def visit_While(self, node):
            return handle_loop(node)

    rewriter = RewriteLoopWithReturn()
    return flatten([rewriter.visit(stmt) for stmt in body])


def _mark_loop_targets_read_after(body):
    """Marks each `for x in ...` whose x is read outside the loop (Python keeps the last x bound):
    the loop then carries x out (stage_stmt's For)."""
    def scope(nodes):
        # (this function's own nodes: not those of a nested function, lambda or comprehension, which
        # are scopes of their own -- a nested function is staged, and marked, by itself)
        out, todo = [], list(nodes)
        while todo:
            n = todo.pop()
            out.append(n)
            for c in ast.iter_child_nodes(n):
                if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp,
                                      ast.DictComp, ast.GeneratorExp, ast.ClassDef)):
                    todo.append(c)
        return out
    nodes = scope(body)
    for loop in nodes:
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
            name = loop.target.id
            # (a read inside a loop that binds the same name -- this one, or a later `for name in`
            # -- reads that loop's binding, not this one's)
            rebinding = [n for n in nodes if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == name]
            inside = {id(x) for n in rebinding for x in scope([n])}
            if any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) and id(n) not in inside
                   for n in nodes):
                loop._hipy_seed_target = True


def rewrite_func(body):
    body = rewrite_loop_return(body)
    body = rewrite_if_return(body)
    body = rewrite_loop_break(body)
    body = rewrite_loop_if_continue(body)
    return body


def stage_function(func, globals, nested=False, outer_context=None):
    match func:
        case ast.FunctionDef(name=name, args=args, body=body, decorator_list=decorators, returns=returns, lineno=lineno,
                             col_offset=col_offset):
            _MarkTestedValues().visit(func)
            _mark_assigned_then_tested(func)
            body = rewrite_func(body)
            _mark_loop_targets_read_after(body)
            res_body = []
            # a name this function defines itself (a nested def, a parameter) shadows an outer
            # function of the same name: a call to it is not a recursive call of that one
            # (stem's porter2 defines its own `stem`)
            shadowed = {n.name for n in ast.walk(func) if isinstance(n, ast.FunctionDef) and n is not func} \
                | {a.arg for a in args.args}
            current_functions = ((outer_context.current_functions - shadowed) | {name}) if outer_context is not None else {name}
            context = StageContext(res_body, globals, nested, current_functions)
            if outer_context and nested:
                context.available_variables = copy.deepcopy(outer_context.available_variables)
            for arg in args.args:
                context.available_variables.add(arg.arg)
            for arg in args.kwonlyargs:
                # Needed for e.g. try/except staging's __closure__
                # parameter (see BindFreeVars/ast.Try's case above): a
                # for/while loop nested inside a try body has its free
                # variables already rewritten to __closure__[...] by the
                # time it's staged, so unless __closure__ itself is a
                # recognized available variable here, the loop's own
                # VariableAnalyzer pass (read_variables ∩
                # available_variables) never identifies __closure__ as a
                # read-only-input, and the generated loop function ends
                # up with no way to reach it at all -- a silently broken
                # reference in the generated C++, not a compile-time
                # error at trace time. Harmless for the later _context
                # kwonlyarg HiPy appends internally below, since that
                # happens after this loop runs and _context is never
                # referenced as an ordinary source-level name anyway.
                context.available_variables.add(arg.arg)
            # todo: also other names might be available
            num_args = len(args.args)
            num_defaults = len(args.defaults)
            for i in range(num_args - num_defaults, num_args):
                default_expr = args.defaults[i - num_args + num_defaults]
                arg_name = args.args[i].arg
                args.defaults[i - num_args + num_defaults] = ast.Constant(value=None, lineno=lineno,
                                                                          col_offset=col_offset)
                need_default = ast.Compare(
                    left=ast.Name(id=arg_name, ctx=ast.Load(), lineno=lineno, col_offset=col_offset),
                    ops=[ast.Is()],
                    comparators=[ast.Constant(value=None, lineno=lineno, col_offset=col_offset)], lineno=lineno,
                    col_offset=col_offset)
                actual_value = ast.IfExp(test=need_default, body=stage_expr(default_expr, context),
                                         orelse=ast.Name(id=arg_name, ctx=ast.Load(), lineno=lineno,
                                                         col_offset=col_offset), lineno=lineno,
                                         col_offset=col_offset)
                res_body.append(
                    ast.Assign(targets=[ast.Name(id=arg_name, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                               value=actual_value, lineno=lineno, col_offset=col_offset))
            if args.vararg is not None:
                res_body.append(
                    ast.Assign(
                        targets=[ast.Name(id=args.vararg.arg, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                        value=stage_context_call("create_tuple", {
                            "elts": ast.Name(id=args.vararg.arg, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)},
                                                 lineno, col_offset, context), lineno=lineno, col_offset=col_offset))
            if args.kwarg is not None:
                res_body.append(
                    ast.Assign(
                        targets=[ast.Name(id=args.kwarg.arg, ctx=ast.Store(), lineno=lineno, col_offset=col_offset)],
                        value=stage_context_call("create_dict_simple", {
                            "d": ast.Name(id=args.kwarg.arg, ctx=ast.Load(), lineno=lineno, col_offset=col_offset)},
                                                 lineno, col_offset, context), lineno=lineno, col_offset=col_offset))

            stage_block(body, context)
            args.kwonlyargs.append(ast.arg(arg="_context", annotation=None, lineno=lineno, col_offset=col_offset))
            args.kw_defaults.append(ast.Constant(value=None, lineno=lineno, col_offset=col_offset))

            return ast.FunctionDef(name=name, args=args, body=res_body, lineno=lineno, col_offset=col_offset,
                                   decorator_list=[])
        case _:
            raise NotImplementedError()


class LineNumberAdapter(ast.NodeVisitor):
    def __init__(self, line_offset, col_offset):
        self.line_offset = line_offset
        self.col_offset = col_offset

    def visit(self, node):
        # If the node has a lineno attribute, adjust it by the line offset
        if hasattr(node, 'lineno'):
            node.lineno += self.line_offset - 1
            node.end_lineno += self.line_offset - 1
        if hasattr(node, 'col_offset'):
            node.col_offset += self.col_offset
            node.end_col_offset += self.col_offset
        # Continue visiting child nodes
        return super().visit(node)


def stage_and_compile(func):
    fn_source = inspect.getsource(func)
    line_offset = inspect.getsourcelines(func)[1]

    d_fn_source = textwrap.dedent(fn_source)
    col_offset = len(fn_source.splitlines()[0]) - len(d_fn_source.splitlines()[0].lstrip())
    fn_source = d_fn_source
    # parse called function
    fn_ast = ast.parse(fn_source)
    LineNumberAdapter(line_offset, col_offset).visit(fn_ast)
    fn_ast.body[0] = stage_function(fn_ast.body[0], func.__globals__)
    # print(ast.dump(fn_ast))
    #print(ast.unparse(fn_ast))
    import hipy.lib.builtins
    globals = {**func.__globals__, "__builtins__": hipy.lib.builtins}
    exec(builtins.compile(fn_ast, filename=inspect.getsourcefile(func), mode="exec"), globals)
    compiled_fn = globals[func.__name__]
    return compiled_fn


def compile_function(hlc_function, arg_types, kw_types, module, fallback, debug, optimize=True):
    compiled_fn= hlc_function.get_compiled_fn()
    base_module=hlc_function.pyfunc.__module__
    mangled_func_name = compiled_fn.__name__  # todo: mangle_func_name(fn_node.name, [arg_types[n] for n in arg_order]) + "_".join(arg_order)
    # todo: check if function already exists
    # todo: real function signature
    problematic = []
    invalid_action_id = -1
    while True:
        # todo: fix
        module.block.ops.clear()
        fn = ir.Function(module, mangled_func_name, [t.ir_type() for t in arg_types], ir.void)
        ctxt = Context(module, fn.body, decisions=problematic, invalid_action_id=invalid_action_id, debug=debug, base_module=base_module)
        ctxt.flag_protocol_depth = 1 if getattr(hlc_function, "python_fallback", None) is not None else 0
        with ctxt.handle_action("args"):
            args = [ctxt.wrap(t.construct(v, ctxt)) for t, v in zip(arg_types, fn.args)]
        if not fallback:
            with ctxt.no_fallback():
                # todo: create abstract values for arguments
                res = compiled_fn(*args, _context=ctxt)
        else:
            res = compiled_fn(*args, _context=ctxt)
        if res is None:
            res = ir.Constant(fn.body, None, ir.void).result
        else:
            res = res.get_ir_value(ctxt)
        ir.Return(fn.body, [res])
        fn.res_type = res.type

        # print("events:")n
        # for event in ctxt.events:
        #    print(event)
        sys.stderr.flush()
        G = nx.DiGraph()
        ids = {}
        bad_node = -1
        G.add_node(bad_node)
        local_problematic = []
        reverse = []

        def get_id(val):
            loc_tuple = val.t_location
            if loc_tuple not in ids:
                ids[loc_tuple] = len(ids)
                reverse.append(val.t_location)
            return ids[loc_tuple]

        astart = time.time()
        for event in ctxt.events:
            # print(event)
            match event:
                case ValueAlias(val1=val1, val2=val2):
                    G.add_edge(get_id(val1), get_id(val2))
                    G.add_edge(get_id(val2), get_id(val1))
                case NestedValueAlias(nested=n, container=c):
                    G.add_edge(get_id(n), get_id(c))
                    G.add_edge(get_id(c), get_id(n))
                case ConvertedToPython(val=val):
                    G.add_edge(get_id(val), bad_node)
                case ValUsage(val=val):
                    if not G.has_node(get_id(val)):
                        G.add_node(get_id(val))
                    if nx.has_path(G, get_id(val), bad_node):
                        local_problematic.append(val.t_location)
                        # print("bad path", val.location)
                        shortest_path = nx.shortest_path(G, source=get_id(val), target=bad_node)
                        # print("shortest path",[ "bad" if n==bad_node else reverse[n] for n in shortest_path])
        # print("analyze",time.time()-astart)

        if len(local_problematic) == 0:
            if optimize:
                import hipy.opt as opt
                opt.run_default_optimizations(module, mangled_func_name)
            return
        else:
            #print("problematic", local_problematic)
            # if invalid_action_id == -3:
            #    break
            #print(module)
            problematic.extend(local_problematic)
            invalid_action_id -= 1


# Python side of the DuckDB wrapper's fallback (cppbackend's generate_duckdb_wrapper):
# _hipy_make_fallback(fn, ret) returns a callable that runs the original UDF and hands back
# None (SQL NULL) or a value of the declared SQL type `ret`.
#
# A UDF is free to return something of another type -- q14's `item.get(key)` gives whatever
# the JSON holds. What that becomes in SQL is not CPython's business but DuckDB's: its Python
# UDF machinery turns 5 into '5', refuses True for VARCHAR, renders a list its own way, ...
# Rather than imitate that, such a result is handed to exactly that machinery (a private
# in-process DuckDB with a Python UDF that returns the value), so the row gets what a native
# DuckDB Python UDF would have produced -- or fails the same way. That path is slow, and only
# taken for results of the wrong type.
_FALLBACK_HELPER = '''def _hipy_make_fallback(fn, ret):
    exact = {"VARCHAR": str, "BIGINT": int, "DOUBLE": float, "BOOLEAN": bool}.get(ret)
    state = []

    def convert(v):
        if not state:
            # The host program has its own DuckDB loaded; RTLD_DEEPBIND keeps this module's
            # copy from resolving its symbols against that one (two versions must not mix).
            import os, sys
            flags = sys.getdlopenflags()
            sys.setdlopenflags(flags | getattr(os, "RTLD_DEEPBIND", 0))
            try:
                import duckdb
            finally:
                sys.setdlopenflags(flags)
            con = duckdb.connect()
            slot = [None]
            con.create_function("_hipy_result", lambda: slot[0], [], ret, null_handling="special", side_effects=True)
            state.extend((con, slot))
        con, slot = state
        slot[0] = v
        return con.execute("select _hipy_result()").fetchone()[0]

    def call(*args):
        v = fn(*args)
        if v is None:
            return None
        if type(v) is exact:
            if exact is int:
                if -9223372036854775808 <= v <= 9223372036854775807:
                    return v
            elif exact is float:
                if v == v and abs(v) != float("inf"):
                    return v
            else:
                return v
        return convert(v)

    return call


# The fallback of a UDF with a typed json.loads (cppbackend's generate_duckdb_wrapper): the row's
# JSON, already parsed by the typed code, arrives as Python objects in this thread's slot
# (_hipy_json_slot_of_thread()), as (the argument's str object, its json.loads result). A copy of
# the UDF whose `json` is the shim below takes it -- once, and only for that very string object;
# anything else is json.loads's. (A list of such pairs: a UDF may parse several of its arguments.)
# One slot per thread: DuckDB's worker threads each hand rows over, and the interpreter may switch
# threads while a fallback runs.
import threading as _hipy_threading
_hipy_json_tls = _hipy_threading.local()


def _hipy_json_slot_of_thread():
    slot = getattr(_hipy_json_tls, "slot", None)
    if slot is None:
        slot = _hipy_json_tls.slot = [None]
    return slot


def _hipy_make_json_shim():
    # (a module like json -- json.dumps and the rest are its own, found as fast as json's --
    # whose loads takes the handed-over document: the slot holds one (str, result) pair, or a
    # list of them when the wrapper handed over several arguments)
    import json as real
    import types
    shim = types.ModuleType("json")
    shim.__dict__.update(real.__dict__)
    real_loads = real.loads

    def loads(s, *args, **kwargs):
        slot = getattr(_hipy_json_tls, "slot", None)
        handed = slot[0] if slot is not None else None
        if handed is not None and not args and not kwargs:
            if type(handed) is tuple:
                if s is handed[0]:
                    slot[0] = None
                    return handed[1]
            else:
                for i, pair in enumerate(handed):
                    if s is pair[0]:
                        del handed[i]
                        return pair[1]
        return real_loads(s, *args, **kwargs)
    shim.loads = loads
    return shim


_hipy_json_shim = _hipy_make_json_shim()


def _hipy_reuse_copy(fn):
    import types
    g = dict(fn.__globals__)
    g["json"] = _hipy_json_shim
    return types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__, fn.__closure__)'''


def _register_udf_fallback(fn, module):
    """If `fn` follows the flag protocol (hipy.speculative.compile_typed sets `python_fallback`
    to the original UDF), make that function, the modules it uses and the result-conversion
    helper above available to the embedding program (the same py_functions/imports mechanism
    the Python bridge uses), and record its name for the DuckDB wrapper."""
    pyfunc = getattr(fn, "python_fallback", None)
    if pyfunc is None:
        return
    import re
    import types
    tree = ast.parse(textwrap.dedent(inspect.getsource(pyfunc)))
    tree.body[0].decorator_list = []
    src = ast.unparse(tree)
    module.py_functions[pyfunc.__name__] = src
    module.py_functions["_hipy_make_fallback"] = _FALLBACK_HELPER
    for name, val in pyfunc.__globals__.items():
        if isinstance(val, types.ModuleType) and re.search(rf"\b{re.escape(name)}\.", src):
            module.imports[name] = val.__name__
    module.udf_fallback = pyfunc.__name__


def compile(fn, arg_types=None, fallback=False, debug=True, optimize=True):
    if arg_types is None:
        arg_types = []
    match fn:
        case HLCFunction():
            module = ir.Module()
            compile_function(fn, arg_types, {}, module, fallback, debug, optimize=optimize)
            _register_udf_fallback(fn, module)

            return module
        case _:
            raise RuntimeError("can not compile function")
