import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.re
import re
# NOTE: except is unreachable: re.findall()/' '.join() on a str input can't fail here.
@hipy.compiled_function
def keywords(input:str)->str:

    text_tokens = re.compile(r'([\d.]+\b|\w+)', re.UNICODE)

    if input:
        try:
            res=text_tokens.findall(input)

            return ' '.join((x for x in res if x != '.' ))
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(keywords('Hello, world! 3.14 is pi.'))
    print(keywords(not_constant('Hello, world! 3.14 is pi.')))


def test_keywords_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
Hello world 3.14 is pi
Hello world 3.14 is pi
""", debug=False)
