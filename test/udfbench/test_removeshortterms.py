import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
# NOTE: without_except omitted: same pre-existing closure/for-comprehension limitation as jsortvalues (see that file).
@hipy.compiled_function
def removeshortterms(jval:str):

    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    try:
        return json.dumps([removeshortwords(name) for name in json.loads(jval)])
    except:
        return "[]"


@hipy.compiled_function
def fn_with_except():
    print(removeshortterms('["ab cd ef"]'))
    print(removeshortterms(not_constant('["ab cd ef"]')))


def test_removeshortterms_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
[""]
[""]
""", debug=False)
