import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


@hipy.compiled_function
def extractmonth(arg: str):

    if arg:
        try:
            return int(arg[arg.find('-')+1:arg.rfind('-')])
        except:
            return -1
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractmonth('2020-06-15'))
    print(extractmonth('not-a-date'))
    print(extractmonth(not_constant('2020-06-15')))
    print(extractmonth(not_constant('not-a-date')))


def test_extractmonth_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
6
-1
6
-1
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def extractmonth_no_except(arg: str):

    if arg:
        return int(arg[arg.find('-')+1:arg.rfind('-')])
    else:
        return None


compiled_extractmonth_no_except = hipy.compiled_function(extractmonth_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_extractmonth_no_except(not_constant('not-a-date')))


def test_extractmonth_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: extractmonth_no_except('not-a-date'))
