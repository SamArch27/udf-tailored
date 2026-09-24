import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
if not hasattr(json, "loads_dict_str_str"):
    json.loads_dict_str_str = json.loads
@hipy.compiled_function
def jsonparse(json_content:str,key1:str):

    try:
        data = json.loads_dict_str_str(json_content)
        return data[key1]
    except:
        return None


@hipy.compiled_function
def fn_with_except():
    print(jsonparse('{"a":"b"}', 'a'))
    print(jsonparse('{"a":"b"}', 'z'))
    print(jsonparse(not_constant('{"a":"b"}'), not_constant('a')))
    print(jsonparse(not_constant('{"a":"b"}'), not_constant('z')))


def test_jsonparse_with_except():
    # The try/except's None branch (missing key) merges dynamically with
    # the str-returning branch, so HiPy substitutes str's default value
    # ("") for it rather than widening to an opaque object -- each
    # missing-key case prints an empty line, not "None".
    hipy.interpreter.check_prints(fn_with_except, """
b

b

""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def jsonparse_no_except(json_content:str,key1:str):

    data = json.loads_dict_str_str(json_content)
    return data[key1]


compiled_jsonparse_no_except = hipy.compiled_function(jsonparse_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_jsonparse_no_except(not_constant('{"a":"b"}'), not_constant('z')))


def test_jsonparse_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: jsonparse_no_except('{"a":"b"}', 'z'))
