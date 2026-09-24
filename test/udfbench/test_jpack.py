import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
# NOTE: except is unreachable for str-typed input: split()/json.dumps on a list[str] can't fail here.
@hipy.compiled_function
def jpack(input:str):

    if input:
        try:
            string_split = input.split()
            return json.dumps([word for word in string_split])
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(jpack('a  b   c'))
    print(jpack(not_constant('a  b   c')))


def test_jpack_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
["a", "b", "c"]
["a", "b", "c"]
""", debug=False)
