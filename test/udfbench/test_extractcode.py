import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


@hipy.compiled_function
def extractcode(project:str):

    if project:
        try:
            return project.split("::")[2]
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractcode('FUNDER::CLASS::PROJ123'))
    print(extractcode('FUNDER::CLASS'))
    print(extractcode(not_constant('FUNDER::CLASS::PROJ123')))
    print(extractcode(not_constant('FUNDER::CLASS')))


def test_extractcode_with_except():
    # See test_extractclass.py's comment: the try/except's None branch
    # merges dynamically with the str-returning branch, so HiPy
    # substitutes str's default value ("") for it rather than widening to
    # an opaque object -- each "no code found" case prints an empty line,
    # not "None".
    hipy.interpreter.check_prints(fn_with_except, """
PROJ123

PROJ123

""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def extractcode_no_except(project:str):

    if project:
        return project.split("::")[2]
    else:
        return None


compiled_extractcode_no_except = hipy.compiled_function(extractcode_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_extractcode_no_except(not_constant('FUNDER::CLASS')))


def test_extractcode_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: extractcode_no_except('FUNDER::CLASS'))
