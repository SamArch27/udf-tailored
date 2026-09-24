import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json


@hipy.compiled_function
def removeshortterms(jval:str):

    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    try:
        return json.dumps([removeshortwords(name) for name in json.loads(jval)])
    except:
        return "[]"


@hipy.compiled_function
def fn_with_except():
    print(removeshortterms('["ab cd ef"]'))
    print(removeshortterms(not_constant('["ab cd ef"]')))


def test_removeshortterms_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
[""]
[""]
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. Same pre-existing closure/for-loop
# limitation as jsortvalues used to hit here, now fixed at the
# Context._for level (see that file's comment for the full explanation).
def removeshortterms_no_except(jval:str):

    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    return json.dumps([removeshortwords(name) for name in json.loads(jval)])


compiled_removeshortterms_no_except = hipy.compiled_function(removeshortterms_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_removeshortterms_no_except(not_constant('not valid json')))


def test_removeshortterms_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: removeshortterms_no_except('not valid json'))
