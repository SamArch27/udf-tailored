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
def dumps(obj):
    """Specialized compiled json.dumps.

    Only supports list[str] input (the counterpart to the list[str]-only
    loads() above) -- serializes it to a JSON array string with standard
    JSON string escaping. Any other input type is a compile-time error
    (NotImplementedError), not a runtime one, since the input's type is
    already statically known at compile time.
    """
    if intrinsics.isoftype(obj, intrinsics.create_type(list, str)):
        return intrinsics.call_builtin("json.dumps_list_str", str, [obj])
    else:
        intrinsics.not_implemented()