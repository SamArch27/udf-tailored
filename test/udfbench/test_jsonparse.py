# ---------------------------------------------------------------------
# UDFBench's jsonparse (q14), compiled for its one JSON type: list[dict[str,str]].
#
# The original UDF accepts a list of objects or a single object. It used to be compiled twice,
# once per shape, through two hand-written json.loads variants (loads_list_dict_str_str and
# loads_dict_str_str). Now it has exactly one specialization, list[dict[str,str]] -- the shape
# every q14 input has (authorid and affiliation are JSON arrays of objects) -- and a document of
# any other shape is answered by CPython through the fallback (hipy.speculative.compile_typed).
# More cases, including what each read checks, are in test_typed_json.py.
# ---------------------------------------------------------------------
import json

from hipy.test_utils import check_typed

CPYTHON = True      # this case is handed to CPython (the fallback is requested)
COMPILED = False    # the compiled code answers this case, exactly as CPython would


def jsonparse(json_content: str, key1: str) -> str:
    try:
        data = json.loads(json_content)
        if isinstance(data, list):
            for item in data:
                return item.get(key1)
        elif isinstance(data, dict):
            return data.get(key1)
        else:
            return None
    except:
        return None


def test_jsonparse_one_type():
    check_typed(jsonparse, "list[dict[str,str]]", [
        (('[{"a":"b"}, {"a":"c"}]', "a"), COMPILED),    # only the first element is returned
        (('[{"a":"b"}, {"a":"c"}]', "z"), COMPILED),    # missing key -> None
        (('[]', "a"), COMPILED),                        # empty list -> None
        (('{"a":"b"}', "a"), CPYTHON),                  # an object, not a list: not this UDF's type
        (('not json', "a"), COMPILED),                  # certainly not JSON: the UDF's except answers
        (('', "a"), COMPILED),
        (('\ufeff[{"a":"b"}]', "a"), COMPILED),        # a byte-order mark: Python refuses it too
        (('[{"a":NaN}]', "a"), CPYTHON),                # simdjson refuses, Python accepts
        (('nul', "a"), COMPILED),
        (('5GENESIS', "a"), COMPILED),                  # a number with text after it: "Extra data"
        (('01', "a"), COMPILED),
        (('-', "a"), COMPILED),
        (('5', "a"), CPYTHON),                          # a lone number is valid JSON of another type
        (('-Infinity', "a"), CPYTHON),
        (('null', "a"), CPYTHON),                       # valid JSON of another type
    ])
