import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


@hipy.compiled_function
def extractday(arg: str):

    if arg:
        try:
            return int(arg[arg.rfind('-')+1:])
        except:
            return -1
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractday('2020-06-15'))
    print(extractday('not-a-date'))
    print(extractday(not_constant('2020-06-15')))
    print(extractday(not_constant('not-a-date')))


def test_extractday_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
15
-1
15
-1
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def extractday_no_except(arg: str):

    if arg:
        return int(arg[arg.rfind('-')+1:])
    else:
        return None


compiled_extractday_no_except = hipy.compiled_function(extractday_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_extractday_no_except(not_constant('not-a-date')))


def test_extractday_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: extractday_no_except('not-a-date'))
