import hipy
import hipy.compiler
import hipy.cppbackend
import hipy.interpreter
from hipy.test_utils import not_constant
import json
import hipy.lib.json


@hipy.compiled_function
def clean(val):
    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    def cleanpy(val):
        name_list = json.loads(val)
        name_list = [name.lower() for name in name_list]
        name_list = [removeshortwords(name) for name in name_list]
        name_list = [sortname(name) for name in name_list]
        return json.dumps(sorted(name_list))
    try:
        return cleanpy(val)
    except:
        return "[]"

@hipy.compiled_function
def fn_roundtrip():
    print(clean(not_constant('["Robert Smith", "AI", "Jane Q. Doe"]')))

def test_foo():
    module = hipy.compiler.compile(fn_roundtrip, fallback=False, release=True)
    cout, cerr, rc = hipy.cppbackend.run(fn_roundtrip.get_name(), module, release=True)