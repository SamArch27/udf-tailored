import hipy
import hipy.compiler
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


def test_clean_full_roundtrip():
    hipy.interpreter.check_prints(fn_roundtrip, '["","doe jane","robert smith"]', debug=False)


@hipy.compiled_function
def fn_roundtrip_bad_input():
    print(clean(not_constant('not valid json')))


def test_clean_full_roundtrip_bad_input():
    hipy.interpreter.check_prints(fn_roundtrip_bad_input, '[]', debug=False)
