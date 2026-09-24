import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json


@hipy.compiled_function
def jsortvalues(jval:str):

    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    try:
        return json.dumps([sortname(name) for name in json.loads(jval)])
    except:
        return "[]"


@hipy.compiled_function
def fn_with_except():
    print(jsortvalues('["b a"]'))
    print(jsortvalues(not_constant('["b a"]')))


def test_jsortvalues_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
["a b"]
["a b"]
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. A nested closure (sortname) used
# inside a for-comprehension that isn't itself wrapped in a try used to
# hit a separate, pre-existing HiPy compiler limitation here (a for-loop
# referencing a free function value, needing ir_type() -- which
# functions don't have -- to thread it through the generated loop
# function's read-only-inputs record); fixed at the Context._for level
# (hipy/context.py) by excluding compile-time-only read-only-inputs
# (like a plain function reference) from that record entirely, since
# calling one is just a direct C++ call to its own already-compiled
# function -- nothing to pass as runtime data.
def jsortvalues_no_except(jval:str):

    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    return json.dumps([sortname(name) for name in json.loads(jval)])


compiled_jsortvalues_no_except = hipy.compiled_function(jsortvalues_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_jsortvalues_no_except(not_constant('not valid json')))


def test_jsortvalues_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: jsortvalues_no_except('not valid json'))
