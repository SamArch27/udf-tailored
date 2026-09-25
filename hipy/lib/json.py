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