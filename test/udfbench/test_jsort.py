import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
@hipy.compiled_function
def jsort(jval:str):

    try:
        return json.dumps(sorted(json.loads(jval)))
    except:
        return "[]"


@hipy.compiled_function
def fn_with_except():
    print(jsort('["b","a","c"]'))
    print(jsort('not valid json'))
    print(jsort(not_constant('["b","a","c"]')))
    print(jsort(not_constant('not valid json')))


def test_jsort_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
["a", "b", "c"]
[]
["a", "b", "c"]
[]
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def jsort_no_except(jval:str):

    return json.dumps(sorted(json.loads(jval)))


compiled_jsort_no_except = hipy.compiled_function(jsort_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_jsort_no_except(not_constant('not valid json')))


def test_jsort_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: jsort_no_except('not valid json'))
