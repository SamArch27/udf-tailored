import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.re
import re


@hipy.compiled_function
def extractprojectid(input: str)->str:
    if input:
        try:
            return re.findall(r"(?<!\d)[0-9]{6}(?!\d)",input)[0]
        except: return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractprojectid('abc 123456 def'))
    print(extractprojectid('no digits here'))
    print(extractprojectid('1234567 too many'))
    print(extractprojectid(not_constant('abc 123456 def')))
    print(extractprojectid(not_constant('no digits here')))
    print(extractprojectid(not_constant('1234567 too many')))


def test_extractprojectid_with_except():
    # Ground truth obtained by running the original, unmodified
    # extractprojectid.py directly in plain Python. The "1234567 too
    # many" case specifically requires real lookbehind/lookahead (every
    # 6-digit substring of a 7-digit run is adjacent to another digit on
    # at least one side, so none of them is an "isolated" 6-digit run) --
    # this is exactly the case std::regex's ECMAScript grammar couldn't
    # express, now handled correctly by the PCRE2-backed regex engine.
    hipy.interpreter.check_prints(fn_with_except, """
123456


123456


""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. Restored now that this UDF goes
# through a real regex call (re.findall, PCRE2-backed) instead of the
# previous hand-written find_isolated_digit_run builtin, which had no
# meaningful plain-Python replay.
def extractprojectid_no_except(input: str)->str:
    if input:
        return re.findall(r"(?<!\d)[0-9]{6}(?!\d)",input)[0]
    else:
        return None


compiled_extractprojectid_no_except = hipy.compiled_function(extractprojectid_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_extractprojectid_no_except(not_constant('1234567 too many')))


def test_extractprojectid_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: extractprojectid_no_except('1234567 too many'))
