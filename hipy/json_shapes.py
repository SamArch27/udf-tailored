# ---------------------------------------------------------------------
# The grammar for the type a UDF's json.loads results are speculated to have
# (hipy/speculative.py's compile_typed, test/differential).
#
# A shape is written exactly like a Python type annotation using only `str`, `list[...]` and
# `dict[str,...]` (JSON object keys are always strings, so the key type is never spelled out),
# nested arbitrarily deep, e.g. "list[str]", "dict[str,str]", "list[dict[str,list[str]]]".
# parse_shape turns it into a small descriptor tuple: ("str",) | ("list", T) | ("dict_str", T).
# ---------------------------------------------------------------------
from typing import get_args, get_origin


class ShapeError(ValueError):
    pass


def parse_shape(shape_str):
    """Parses a shape string like "list[dict[str,str]]" into a descriptor
    tuple: ("str",), ("list", <descriptor>), or ("dict_str", <descriptor>).
    Uses Python's own generic-alias syntax (list[str], dict[str, X], ...)
    via eval() in a namespace containing only list/dict/str -- so the
    grammar this accepts is exactly what Python's own subscripted
    list/dict types accept, and malformed input (unbalanced brackets,
    unknown names, wrong arity) raises a plain, ordinary Python
    exception from eval/get_args, not a silent wrong parse.
    """
    try:
        annotation = eval(shape_str, {"__builtins__": {}}, {"list": list, "dict": dict, "str": str})
    except Exception as e:
        raise ShapeError(f"could not parse shape {shape_str!r}: {e}") from e
    shape = _parse_annotation(annotation, shape_str)
    if shape[0] not in ("list", "dict_str"):
        raise ShapeError(f"top-level shape must be list[...] or dict[str,...], got {shape_str!r}")
    return shape


def _parse_annotation(annotation, shape_str):
    if annotation is str:
        return ("str",)
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is list:
        if len(args) != 1:
            raise ShapeError(f"list[...] must have exactly one type argument, got {shape_str!r}")
        return ("list", _parse_annotation(args[0], shape_str))
    if origin is dict:
        if len(args) != 2 or args[0] is not str:
            raise ShapeError(f"dict[...] must be dict[str, <shape>], got {shape_str!r}")
        return ("dict_str", _parse_annotation(args[1], shape_str))
    raise ShapeError(f"unsupported shape element in {shape_str!r}: {annotation!r} "
                      f"(only str, list[...], and dict[str,...] are supported)")
