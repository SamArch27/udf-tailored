import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.math
import math
@hipy.compiled_function
def log_10(x:float):

    try:
        return math.log10(x)
    except:
        return 0.0


@hipy.compiled_function
def fn_with_except():
    print(log_10(100.0))
    print(log_10(-5.0))
    print(log_10(not_constant(100.0)))
    print(log_10(not_constant(-5.0)))


def test_log_10_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
2.0
0.0
2.0
0.0
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def log_10_no_except(x:float):

    return math.log10(x)


compiled_log_10_no_except = hipy.compiled_function(log_10_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_log_10_no_except(not_constant(-5.0)))


def test_log_10_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: log_10_no_except(-5.0))
