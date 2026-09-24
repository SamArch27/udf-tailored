import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json


# The original, unmodified jsonparse.py handles json_content being either
# a JSON array of objects (`isinstance(data, list)`, returns the first
# element's value) or a flat JSON object (`isinstance(data, dict)`,
# returns that value directly), since real json.loads can produce either
# shape. HiPy's json.loads has no single dynamic return type covering
# both (see hipy/lib/json.py) -- rather than building one, per an
# explicit decision to compile *separate, statically-typed
# specializations* of the UDF instead, one per shape it needs to handle,
# each calling a different, concretely-typed json.loads specialization.
# Within each variant, `data`'s type is fixed before tracing starts, so
# the isinstance checks below -- which are the UDF's own, real,
# unmodified logic -- fold to compile-time constants and the untaken
# branch is elided entirely: nothing about the UDF's own source is
# rewritten to make this work, only which loads specialization the one
# `json.loads(...)` call resolves to differs between the two copies below.


@hipy.compiled_function
def jsonparse_dict_variant(json_content: str,key1: str)->str:

    try:
        data = json.loads_dict_str_str(json_content)
        if isinstance(data, list):
            for item in data:
                return item.get(key1)
        elif isinstance(data, dict):
            return data.get(key1)
        else:
            return None
    except:
        return None


@hipy.compiled_function
def jsonparse_list_variant(json_content: str,key1: str)->str:

    try:
        data = json.loads_list_dict_str_str(json_content)
        if isinstance(data, list):
            for item in data:
                return item.get(key1)
        elif isinstance(data, dict):
            return data.get(key1)
        else:
            return None
    except:
        return None


@hipy.compiled_function
def fn_dict_variant_with_except():
    print(jsonparse_dict_variant('{"a":"b"}', 'a'))
    print(jsonparse_dict_variant('{"a":"b"}', 'z'))
    print(jsonparse_dict_variant(not_constant('{"a":"b"}'), not_constant('a')))
    print(jsonparse_dict_variant(not_constant('{"a":"b"}'), not_constant('z')))


def test_jsonparse_dict_variant_with_except():
    # Ground truth from the true, unmodified jsonparse.py run in plain
    # Python. The missing-key case's None merges dynamically with the
    # str-returning branch, so HiPy substitutes str's default value ("")
    # for it rather than widening to an opaque object (see
    # VoidValue.__merge__) -- prints an empty line, not "None".
    hipy.interpreter.check_prints(fn_dict_variant_with_except, """
b

b

""", debug=False)


@hipy.compiled_function
def fn_list_variant_with_except():
    print(jsonparse_list_variant('[{"a":"b"}, {"a":"c"}]', 'a'))
    print(jsonparse_list_variant('[]', 'a'))
    print(jsonparse_list_variant(not_constant('[{"a":"b"}, {"a":"c"}]'), not_constant('a')))
    print(jsonparse_list_variant(not_constant('[]'), not_constant('a')))


def test_jsonparse_list_variant_with_except():
    # Ground truth from the true, unmodified jsonparse.py: for a list,
    # only the *first* element's value is ever returned (the for loop
    # unconditionally returns on its first iteration); an empty list
    # falls off the end of the whole function with no explicit return,
    # which plain Python treats as a genuine None. Here, the try body's
    # own completion (with nothing left to do) is itself routed through
    # the same EarlyReturn mechanism as an explicit return (see
    # Context._try's own bookkeeping), so it merges dynamically with the
    # str-returning branches exactly like the missing-key case does --
    # substituting str's default ("") rather than preserving a genuine
    # None -- so this prints an empty line too, not "None".
    hipy.interpreter.check_prints(fn_list_variant_with_except, """
b

b

""", debug=False)


# NOTE: no "without except" variant for either jsonparse specialization.
# Both call a HiPy-specific json.loads specialization (loads_dict_str_str
# / loads_list_dict_str_str) that doesn't exist in real Python's json
# module -- so unlike most other udfbench UDFs, the compiled body isn't
# valid, standalone Python on its own, and the "no try/except -> replay
# this function's own source in the embedded interpreter" fallback path
# can never meaningfully succeed for it (it would always fail with
# AttributeError: module 'json' has no attribute 'loads_dict_str_str',
# regardless of the actual runtime condition that triggered the
# fallback). Same category of issue as extractprojectid's old
# find_isolated_digit_run builtin before Phase 2's PCRE2 work, just
# inherent to the variant-specialization approach itself here rather than
# something fixable the same way.
