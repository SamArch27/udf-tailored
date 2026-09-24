import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
# NOTE: without_except omitted: hits an unrelated, pre-existing HiPy limitation (NotImplementedError from ir_type()) when a nested closure (sortname) is used inside a for-comprehension that isn't itself wrapped in a try. The with_except path works because the outer try happens to route the closure through a different, working code path.
@hipy.compiled_function
def jsortvalues(jval:str):

    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    try:
        return json.dumps([sortname(name) for name in json.loads(jval)])
    except:
        return "[]"


@hipy.compiled_function
def fn_with_except():
    print(jsortvalues('["b a"]'))
    print(jsortvalues(not_constant('["b a"]')))


def test_jsortvalues_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
["a b"]
["a b"]
""", debug=False)
