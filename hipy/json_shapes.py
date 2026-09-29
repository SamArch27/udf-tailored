# ---------------------------------------------------------------------
# A small, generic shape grammar for "the concrete shape a piece of JSON
# turns out to have", used by hipy/speculative.py's compile_speculative
# to let each UDF specialize on whatever candidate shapes make sense for
# it -- not just a fixed, hand-written menu of 4 shapes (the previous
# version of this mechanism could only classify/convert list[str],
# dict[str,str], list[list[str]], and list[dict[str,str]], each backed by
# its own hand-written pair of C++ functions in cppbackend/builtin.h).
#
# A shape is written exactly like a Python type annotation using only
# `str`, `list[...]`, and `dict[str,...]` (JSON object keys are always
# strings, so the key type is never spelled out), nested arbitrarily deep,
# e.g. "list[str]", "dict[str,str]", "list[dict[str,list[str]]]". This
# module is the single source of truth for that grammar: parsing a shape
# string into a small descriptor tuple, mangling a descriptor into a
# unique, valid-C++-identifier-safe key (used both to name generated C++
# helper functions and as a memoization key), building the matching HiPy
# static Type object directly (see hipy_type), and giving the matching
# C++ type name (see cpp_type). hipy/cppbackend/__init__.py's codegen for
# the "json.parse_dispatch" builtin walks the same descriptor to generate
# the corresponding C++ classify/convert functions on demand -- see
# _ensure_json_shape_helpers there.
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


def mangle_shape(shape):
    """A C++-identifier-safe, unique-per-distinct-shape string, used both
    to name generated C++ helper functions (hipy/cppbackend/__init__.py)
    and as a dict key for memoizing/deduplicating them."""
    kind = shape[0]
    if kind == "str":
        return "str"
    if kind == "list":
        return f"list_{mangle_shape(shape[1])}"
    if kind == "dict_str":
        return f"dictstr_{mangle_shape(shape[1])}"
    raise ShapeError(f"unknown shape descriptor {shape!r}")


def hipy_type(shape):
    """Builds the actual HiPy static Type object (hipy.value.Type instance,
    with a real .ir_type()) matching `shape` -- e.g. for
    ("list", ("dict_str", ("str",))) this returns exactly the Type
    intrinsics.create_type(list, intrinsics.create_type(dict, str, str))
    would build from traced source, but computed directly here from
    hipy.lib.builtins' own classes (list.__hipy_create_type__(...), etc.
    -- the same classmethods intrinsics.create_type itself ultimately
    calls), since this is used from hipy/speculative.py's _parse_dispatch,
    a @hipy.raw function with no traced call site of its own to write
    intrinsics.create_type(...) into."""
    import hipy.lib.builtins as hipy_builtins
    kind = shape[0]
    if kind == "str":
        return hipy_builtins.str.__hipy_create_type__()
    if kind == "list":
        return hipy_builtins.list.__hipy_create_type__(hipy_type(shape[1]))
    if kind == "dict_str":
        return hipy_builtins.dict.__hipy_create_type__(hipy_builtins.str.__hipy_create_type__(), hipy_type(shape[1]))
    raise ShapeError(f"unknown shape descriptor {shape!r}")


def cpp_type(shape):
    """The C++ type generated code should use for a value of this shape --
    matches exactly what hipy/cppbackend/__init__.py's generate_type
    produces for the corresponding HiPy ir.ListType/ir.DictType/
    ir.StringType (always boxed, i.e. builtin::ref_ptr<...>, matching how
    every existing hand-written json_loads_* in cppbackend/builtin.h
    returns its result)."""
    kind = shape[0]
    if kind == "str":
        return "std::string"
    if kind == "list":
        return f"builtin::ref_ptr<std::vector<{cpp_type(shape[1])}>>"
    if kind == "dict_str":
        # builtin::string_keyed_map<V> (transparent std::string_view/
        # std::string hash+equal, see cppbackend/builtin_commons.h) --
        # matches generate_dict_cpp_type in hipy/cppbackend/__init__.py,
        # which every plain string-keyed ir.DictType goes through.
        return f"builtin::ref_ptr<builtin::string_keyed_map<{cpp_type(shape[1])}>>"
    raise ShapeError(f"unknown shape descriptor {shape!r}")