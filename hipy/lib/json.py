__HIPY_MODULE__ = "json"

import sys

import hipy
from hipy import intrinsics
from hipy.value import raw_module

import json as _json

hipy.register(sys.modules[__name__])
original = raw_module(_json)


@hipy.compiled_function
def loads(s):
    """Specialized compiled json.loads.

    Unlike real json.loads (which can return str/int/float/bool/None/list/dict
    depending on content), this specialization always returns list[str] --
    that's the only shape HiPy can give a static C++ type to without a much
    larger type-inference/variant-based effort. At runtime it parses `s` and
    raises if the JSON is malformed, if the top-level value isn't an array,
    or if any element of the array isn't a string.
    """
    return intrinsics.call_builtin("json.loads_list_str", intrinsics.create_type(list, str), [s])

@hipy.compiled_function
def loads_dict_str_str(s):
    """Specialized json.loads for a flat JSON object with string values,
    e.g. {"a": "b"}. Companion to loads() above (which is specialized to
    list[str]) -- not part of real json's API, this is HiPy's hardcoded
    dict[str,str] shape, for UDFs (like jsonparse) that need an object
    rather than an array. Raises (sets an error) if the JSON is malformed,
    the top-level value isn't an object, or any value isn't a string.
    """
    return intrinsics.call_builtin("json.loads_dict_str_str", intrinsics.create_type(dict, str, str), [s])


@hipy.compiled_function
def loads_list_dict_str_str(s):
    """Specialized json.loads for a JSON array of flat string-valued
    objects, e.g. [{"a": "b"}, {"c": "d"}] -- i.e. list[dict[str,str]].
    Companion to loads_dict_str_str above, for UDFs (like jsonparse) that
    need to handle the array-of-objects shape real json.loads can
    produce. Raises (sets an error) if the JSON is malformed, the
    top-level value isn't an array, any element isn't an object, or any
    element's value isn't a string.
    """
    return intrinsics.call_builtin("json.loads_list_dict_str_str",
                                   intrinsics.create_type(list, intrinsics.create_type(dict, str, str)), [s])


@hipy.compiled_function
def loads_list_list_str(s):
    """Specialized json.loads for a JSON array of arrays of strings, e.g.
    [["a","1"],["b","2"]] -- i.e. list[list[str]]. Companion to
    loads_list_str above, for UDFs (like jaccard) that need to handle
    array elements that are themselves arrays. Raises (sets an error) if
    the JSON is malformed, the top-level value isn't an array, any
    element isn't an array, or any inner element isn't a string.
    """
    return intrinsics.call_builtin("json.loads_list_list_str",
                                   intrinsics.create_type(list, intrinsics.create_type(list, str)), [s])


@hipy.compiled_function
def dumps(obj):
    """Specialized compiled json.dumps.

    Only supports list[str] input (the counterpart to the list[str]-only
    loads() above) -- serializes it to a JSON array string with standard
    JSON string escaping. Any other input type is a compile-time error
    (NotImplementedError), not a runtime one, since the input's type is
    already statically known at compile time.

    Written as a plain traced for loop (mirroring str.join's own
    implementation in hipy/lib/builtins.py) rather than a single opaque
    bulk builtin, specifically so that when `obj` is itself the result of
    a list comprehension/genexp feeding straight into this call, HiPy's
    generic producer/consumer loop fusion (hipy/opt/list_patterns.py)
    can fuse the two loops and skip materializing the intermediate list
    entirely -- the same way it already does for str.join and
    collections.Counter, which are traced loops for the same reason. The
    only genuinely new C++ is the one-element `json.dumps_str_escape`
    leaf builtin below (JSON-quote/escape a single string), not a whole
    new streaming-append op.
    """
    if intrinsics.isoftype(obj, intrinsics.create_type(list, str)):
        result = "["
        first = True
        for s in obj:
            if not first:
                result = result + ", "
            first = False
            result = result + intrinsics.call_builtin("json.dumps_str_escape", str, [s])
        return result + "]"
    else:
        intrinsics.not_implemented()

# ---------------------------------------------------------------------
# Typed JSON handles: what `json.loads(...)` returns in a UDF compiled by
# hipy.speculative.compile_typed.
#
# The UDF is typed as if the text had a given shape (hipy/json_shapes.py: str, list[T],
# dict[str,T], nested), but nothing is converted up front: a json_list / json_dict is a handle
# into the parsed document (IR type ir.json, a simdjson::dom::element), and each operation
# checks only the value it touches -- see the "Typed JSON handles" block in
# cppbackend/builtin.h for the runtime half and for what happens when a value does not have
# the speculated type (the CPython fallback is requested).
#
# A handle is a read-only value, not an object with identity, so it is never boxed. It
# supports the read operations: iteration, len, indexing, `in`, truth, .get/.keys/.values/
# .items, isinstance/type checks. Anything else (mutation, printing, passing it to a builtin
# that wants a real container) is a compile-time error -- copy it first (`list(h)`,
# `[x for x in h]`, `sorted(h)`, ... all just iterate). Elements that are themselves lists or
# dicts are handles too; elements of type str are copied out as real strings.
# ---------------------------------------------------------------------
import hipy.ir as _ir
import hipy.lib.builtins as _hb
from hipy.value import Value as _Value, Type as _Type, TypeValue as _TypeValue, ValueHolder as _ValueHolder, \
    CValue as _CValue


def _shape_type(shape):
    """The HiPy type of a value of a json_shapes shape, as a handle exposes it."""
    if shape[0] == "str":
        return _hb.str.__hipy_create_type__()
    if shape[0] == "list":
        return json_list.T(shape[1])
    return json_dict.T(shape[1])


def _child(context, element, shape):
    """`element` (a ValueHolder of a json_element, i.e. an unchecked child) as a value of `shape`."""
    if shape[0] == "str":
        return context.wrap(context.call_builtin("json.as_str", _shape_type(shape), [element]))
    return context.wrap(_shape_type(shape).construct(element.get_ir_value(context), context))


class _HandleType(_Type):
    """Common part of the handle types below: all are ir.json at runtime."""
    cls = None

    def ir_type(self):
        return _ir.json

    def get_cls(self):
        return self.cls

    def default_value(self, context):
        # stands in for a Python None merged with a handle (e.g. `d.get(k)` of a missing key):
        # JSON null, which every later use of it as a list/dict reports as a mismatch
        return context.wrap(context.call_builtin("json.null", self, [], side_effects=False))


@hipy.classdef
class json_element(_Value):
    """A child of a handle that has not been given its shape yet (internal)."""
    __HIPY_MUTABLE__ = False
    __HIPY_NESTED_OBJECTS__ = False

    def __init__(self, value):
        super().__init__(value)

    @hipy.raw
    def __topython__(self, _context):
        raise NotImplementedError("a JSON handle cannot be passed to Python")

    @hipy.raw
    def __hipy__repr__(self, _context):
        # (not NotImplementedError: builtins.repr would answer with a compile-time constant)
        raise TypeError("repr() / str() of a JSON handle is not supported")

    class T(_HandleType):
        def construct(self, value, context):
            return json_element(value)

        def __eq__(self, other):
            return isinstance(other, json_element.T)

    @staticmethod
    def __hipy_create_type__(*args):
        return json_element.T()

    def __hipy_get_type__(self):
        return json_element.T()


@hipy.classdef
class _json_iterator(_Value):
    """Iterator over a handle: `builtin` is the loop builtin (json.list_iter, json.dict_iter_keys,
    ...), `element_type` what it passes to the loop body per element."""

    def __init__(self, handle, builtin, element_type, value=None):
        super().__init__(value)
        self._handle = handle
        self._builtin = builtin
        self._iter_element_type = element_type

    def __track__(self, iter_value, context):
        pass                                    # elements are values, there is nothing to alias

    @hipy.raw
    def __itertype__(self, _context):
        return _context.wrap(_TypeValue(self.value._iter_element_type))

    @hipy.raw
    def __iterate__(self, loopfn, x, iter_vals, _context):
        res_type = iter_vals.value.__hipy_get_type__()
        return _context.wrap(_context.call_builtin(self.value._builtin, res_type,
                                                    [loopfn, x, iter_vals, self.value._handle]))

    @hipy.raw
    def __topython__(self, _context):
        raise NotImplementedError("a JSON handle cannot be passed to Python")

    @hipy.raw
    def __hipy__repr__(self, _context):
        # (not NotImplementedError: builtins.repr would answer with a compile-time constant)
        raise TypeError("repr() / str() of a JSON handle is not supported")

    def __abstract__(self, context):
        return self

    def __hipy_create_type__(*args):
        raise NotImplementedError()

    def __hipy_get_type__(self):
        raise NotImplementedError()


@hipy.classdef
class _json_view(_Value):
    """d.keys() / d.values() / d.items() of a json_dict: iterable, with a length."""

    def __init__(self, handle, builtin, element_type, value=None):
        super().__init__(value)
        self._handle = handle
        self._builtin = builtin
        self._iter_element_type = element_type

    @hipy.raw
    def __iter__(self, _context):
        v = self.value
        return _context.wrap(_json_iterator(v._handle, v._builtin, v._iter_element_type))

    @hipy.raw
    def __len__(self, _context):
        return _context.perform_call(_context.get_attr(self.value._handle, "__len__"), [])

    @hipy.raw
    def __topython__(self, _context):
        raise NotImplementedError("a JSON handle cannot be passed to Python")

    @hipy.raw
    def __hipy__repr__(self, _context):
        # (not NotImplementedError: builtins.repr would answer with a compile-time constant)
        raise TypeError("repr() / str() of a JSON handle is not supported")

    def __abstract__(self, context):
        return self

    def __hipy_create_type__(*args):
        raise NotImplementedError()

    def __hipy_get_type__(self):
        raise NotImplementedError()


def _int_type():
    return _hb.int.__hipy_create_type__()


def _bool_type():
    return _hb.bool.__hipy_create_type__()


@hipy.classdef
class json_list(_Value):
    """A handle typed list[<shape>]."""
    __HIPY_MUTABLE__ = False
    __HIPY_NESTED_OBJECTS__ = False
    __hipy_acts_as__ = (_hb.list,)              # isinstance(h, list) / type(h) == list

    def __init__(self, value, shape):
        super().__init__(value)
        self._shape = shape
        self._element_type = _shape_type(shape)

    class T(_HandleType):
        def __init__(self, shape):
            self.shape = shape

        def construct(self, value, context):
            return json_list(value, self.shape)

        def __eq__(self, other):
            return isinstance(other, json_list.T) and self.shape == other.shape

        def __repr__(self):
            return f"json_list.T({self.shape})"

    @staticmethod
    def __hipy_create_type__(*args):
        return json_list.T(args[0])

    def __hipy_get_type__(self):
        return json_list.T(self._shape)

    @hipy.raw
    def __topython__(self, _context):
        raise NotImplementedError("a JSON handle cannot be passed to Python")

    @hipy.raw
    def __hipy__repr__(self, _context):
        # (not NotImplementedError: builtins.repr would answer with a compile-time constant)
        raise TypeError("repr() / str() of a JSON handle is not supported")

    @hipy.raw
    def __hipy_observe_type__(self, _context):
        """A static answer about this value's type (isinstance, `is None`, ...) is about to be
        given: make the runtime check that the value really is a list."""
        _context.call_builtin("json.expect_list", None, [self])

    @hipy.raw
    def __len__(self, _context):
        return _context.wrap(_context.call_builtin("json.list_len", _int_type(), [self]))

    @hipy.raw
    def __iter__(self, _context):
        return _context.wrap(_json_iterator(self, "json.list_iter", self.value._element_type))

    @hipy.raw
    def _at(self, index, _context):
        return _context.wrap(_context.call_builtin("json.list_at", self.value._element_type, [self, index]))

    @hipy.compiled_function
    def __getitem__(self, item):
        if intrinsics.isa(item, int):
            if item < 0:
                item = len(self) + item
            return self._at(item)
        elif intrinsics.isa(item, slice):
            if item.step is not None:
                intrinsics.not_implemented()
            n = len(self)
            start = _hb._slice_bound(item.start if item.start is not None else 0, n)
            stop = _hb._slice_bound(item.stop if item.stop is not None else n, n)
            return [self._at(i) for i in range(start, stop)]
        else:
            intrinsics.not_implemented()

    @hipy.compiled_function
    def __contains__(self, item):
        found = False
        for i in self:
            if i == item:
                found = True
        return found


json_list.T.cls = json_list


@hipy.classdef
class json_dict(_Value):
    """A handle typed dict[str, <shape>]."""
    __HIPY_MUTABLE__ = False
    __HIPY_NESTED_OBJECTS__ = False
    __hipy_acts_as__ = (_hb.dict,)

    def __init__(self, value, shape):
        super().__init__(value)
        self._shape = shape
        self._key_type = _hb.str.__hipy_create_type__()
        self._value_type = _shape_type(shape)

    class T(_HandleType):
        def __init__(self, shape):
            self.shape = shape

        def construct(self, value, context):
            return json_dict(value, self.shape)

        def __eq__(self, other):
            return isinstance(other, json_dict.T) and self.shape == other.shape

        def __repr__(self):
            return f"json_dict.T({self.shape})"

    @staticmethod
    def __hipy_create_type__(*args):
        return json_dict.T(args[0])

    def __hipy_get_type__(self):
        return json_dict.T(self._shape)

    @hipy.raw
    def __topython__(self, _context):
        raise NotImplementedError("a JSON handle cannot be passed to Python")

    @hipy.raw
    def __hipy__repr__(self, _context):
        # (not NotImplementedError: builtins.repr would answer with a compile-time constant)
        raise TypeError("repr() / str() of a JSON handle is not supported")

    @hipy.raw
    def __hipy_observe_type__(self, _context):
        _context.call_builtin("json.expect_dict", None, [self])

    @staticmethod
    def _str_key(key):
        # A key of another type can never be found in a JSON object, but the compiled lookup
        # compares strings: leave that case to a compile error rather than guess.
        if not isinstance(key.value, _hb.str):
            raise NotImplementedError("JSON dict keys are strings")

    @hipy.raw
    def __len__(self, _context):
        return _context.wrap(_context.call_builtin("json.dict_len", _int_type(), [self]))

    @hipy.raw
    def __contains__(self, key, _context):
        json_dict._str_key(key)
        return _context.wrap(_context.call_builtin("json.dict_contains", _bool_type(), [self, key]))

    @hipy.raw
    def __getitem__(self, key, _context):
        json_dict._str_key(key)
        return _context.wrap(_context.call_builtin("json.dict_get", self.value._value_type, [self, key]))

    @hipy.raw
    def _find(self, key, _context):
        """(found, value) in one scan; `value` is only meaningful (and only checked) if found."""
        json_dict._str_key(key)
        from hipy.internal_values import _named_tuple
        t = _named_tuple.NamedTupleType("JsonLookup", ["found", "element"], [_bool_type(), json_element.T()])
        return _context.wrap(_context.call_builtin("json.dict_find", t, [self, key]))

    @hipy.raw
    def _typed(self, element, _context):
        return _child(_context, element, self.value._shape)

    @hipy.compiled_function
    def get(self, key, default=None):
        r = self._find(key)
        if r.found:
            return self._typed(r.element)
        else:
            return default

    @hipy.raw
    def __iter__(self, _context):
        return _context.wrap(_json_iterator(self, "json.dict_iter_keys", self.value._key_type))

    @hipy.raw
    def keys(self, _context):
        return _context.wrap(_json_view(self, "json.dict_iter_keys", self.value._key_type))

    @hipy.raw
    def values(self, _context):
        return _context.wrap(_json_view(self, "json.dict_iter_values", self.value._value_type))

    @hipy.raw
    def items(self, _context):
        pair = _hb.tuple.TupleType([self.value._key_type, self.value._value_type])
        return _context.wrap(_json_view(self, "json.dict_iter_items", pair))


json_dict.T.cls = json_dict


def handle_type(shape):
    """The type `json.loads` has in a UDF compiled for `shape` (a parsed json_shapes shape)."""
    return _shape_type(shape)
