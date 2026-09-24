import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


@hipy.compiled_function
def extractclass(project:str):

    if project:
        try:
            return project.split("::")[1]
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractclass('FUNDER::CLASS::PROJ123'))
    print(extractclass('FUNDER'))
    print(extractclass(not_constant('FUNDER::CLASS::PROJ123')))
    print(extractclass(not_constant('FUNDER')))


def test_extractclass_with_except():
    # The try/except's two branches (str from project.split(...)[1], vs
    # `return None` from either the except or the `if project:` else)
    # merge dynamically regardless of whether the input string itself was
    # a compile-time constant. HiPy has no Optional type, so instead of
    # widening that merge to an opaque, untyped object, the None side is
    # materialized as a real str using its default value ("") -- see
    # VoidValue.__merge__ -- which is why every "no class found" case
    # below prints an empty line rather than "None".
    hipy.interpreter.check_prints(fn_with_except, """
CLASS

CLASS

""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def extractclass_no_except(project:str):

    if project:
        return project.split("::")[1]
    else:
        return None


compiled_extractclass_no_except = hipy.compiled_function(extractclass_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_extractclass_no_except(not_constant('FUNDER')))


def test_extractclass_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: extractclass_no_except('FUNDER'))
