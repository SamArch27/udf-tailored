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
        return sorted(name_list)
    try:
        res = cleanpy(val)
        return res
    except:
        return []


@hipy.compiled_function
def fn():
    print(clean(not_constant('["Robert Smith", "AI", "Jane Q. Doe"]')))


def test_clean_with_json():
    hipy.interpreter.check_prints(fn, "['', 'doe jane', 'robert smith']", debug=False)


@hipy.compiled_function
def fn_bad_json():
    print(clean(not_constant('not json at all')))


def test_clean_with_bad_json_falls_back_to_empty():
    hipy.interpreter.check_prints(fn_bad_json, "[]", debug=False)


@hipy.compiled_function
def fn_wrong_shape():
    # a JSON object instead of an array of strings -- must be caught
    print(clean(not_constant('{"not": "a list"}')))


def test_clean_with_wrong_shape_falls_back_to_empty():
    hipy.interpreter.check_prints(fn_wrong_shape, "[]", debug=False)
