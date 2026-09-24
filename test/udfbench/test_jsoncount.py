import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
@hipy.compiled_function
def jsoncount(jval: str):

    try:
        if jval[0]=='[':
            tot_json = json.loads(jval)
            return int(len(tot_json))
        else:
            return 1
    except:
        return None


@hipy.compiled_function
def fn_with_except():
    print(jsoncount('["a","b","c"]'))
    print(jsoncount(''))
    print(jsoncount(not_constant('["a","b","c"]')))
    print(jsoncount(not_constant('')))


def test_jsoncount_with_except():
    # The try/except's None branch merges dynamically with the
    # int-returning branch, so HiPy substitutes int's default value (0)
    # for it rather than widening to an opaque object -- the
    # empty-string case (jval[0] raises) prints 0, not "None".
    hipy.interpreter.check_prints(fn_with_except, """
3
0
3
0
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def jsoncount_no_except(jval: str):

    if jval[0]=='[':
        tot_json = json.loads(jval)
        return int(len(tot_json))
    else:
        return 1


compiled_jsoncount_no_except = hipy.compiled_function(jsoncount_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_jsoncount_no_except(not_constant('')))


def test_jsoncount_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: jsoncount_no_except(''))
