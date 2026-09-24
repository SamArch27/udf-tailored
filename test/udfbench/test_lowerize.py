import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


# NOTE: except is unreachable: str.lower() can't fail on a str-typed input.
@hipy.compiled_function
def lowerize(val: str):

    if val:
        try:
            return val.lower()
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(lowerize('ABC'))
    print(lowerize(not_constant('ABC')))


def test_lowerize_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
abc
abc
""", debug=False)
