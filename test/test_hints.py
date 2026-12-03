# Hint extraction (hipy/hints): the AST extractor finds what a hint can be about, and
# validation keeps only the hints that fit it. Nothing is compiled here.
import json
import os
import re

import hipy.hints as hints

# Small versions of UDFBench UDFs, written the way UDFBench writes them
SOURCE = '''
import json
import re

_stopwords = set(["the", "of", "and", "a", "in", "über"])
_mutable = {"x", "y"}


# Extractday: reads a date (as a string) and extracts an integer with the day
def extractday(self, arg: str) -> int:
    if arg:
        try:
            return int(arg[arg.rfind('-')+1:])
        except:
            return -1
    else:
        return None


def jsort(jval: str) -> str:
    try:
        return json.dumps(sorted(json.loads(jval)))
    except:
        return "[]"


def converttoeuro(x: float, y: str) -> float:
    euro_equals = {'EUR': 1.00, 'USD': 1.09, 'GBP': 0.85}
    try:
        return float(x) / euro_equals[y]
    except:
        return 0.0


def filterstopwords(words: str) -> str:
    return ' '.join([k for k in words.split(' ') if k not in _stopwords])


def projectid(text: str) -> str:
    return re.findall(r"(?<!\\d)[0-9]{6}(?!\\d)", text)[0]


def grows(word: str) -> int:
    _mutable.add(word)
    return len(_mutable)
'''


def features(fn, **kw):
    return hints.extract_source(SOURCE, fn, **kw)


class Table(hints.HintPredictor):
    def __init__(self, table):
        self.table = table

    def predict(self, features):
        return self.table.get(features.name, {})


# --- the extractor ----------------------------------------------------------------------------
def test_string_argument_operations():
    f = features("extractday")
    assert [a.name for a in f.string_arguments] == ["arg"]          # (self is not an argument)
    assert {"rfind", "slice", "int"} <= set(f.string_arguments[0].operations)
    assert "concat" not in f.string_arguments[0].operations         # (rfind(...)+1 adds ints)
    assert f.dynamic_calls == [] and f.static_structures == []


def test_source_keeps_the_comments_above_the_udf():
    assert "# Extractday" in features("extractday").source


def test_dynamic_calls():
    f = features("jsort")
    assert sorted(c.function for c in f.dynamic_calls) == ["json.dumps", "json.loads"]
    assert f.string_arguments[0].operations == ["json.loads"]


def test_dynamic_call_imported_by_name():
    f = hints.extract_source("from json import loads as parse\n\ndef f(s: str):\n    return parse(s)[0]\n", "f")
    assert [c.function for c in f.dynamic_calls] == ["json.loads"]


def test_local_dict_and_module_set():
    d = features("converttoeuro").static_structures
    assert [(s.kind, s.name, s.keys, s.read_only) for s in d] == [("dict", "euro_equals", ["EUR", "USD", "GBP"], True)]
    assert features("converttoeuro").string_argument("y").operations == ["key"]
    s = features("filterstopwords").static_structures
    assert [(s.kind, s.name, len(s.keys), s.read_only) for s in s] == [("set", "_stopwords", 6, True)]


def test_only_structures_the_udf_reads():
    assert features("extractday").static_structures == []


def test_modified_structure_is_not_read_only():
    [s] = features("grows").static_structures
    assert s.name == "_mutable" and not s.read_only
    assert features("grows").lookup_tables() == []


def test_regex_pattern():
    [s] = features("projectid").static_structures
    assert s.kind == "regex" and s.pattern == r"(?<!\d)[0-9]{6}(?!\d)"


def test_string_args_from_sql_types():
    # (QURE's UDFs have no annotations: the SQL signature says which arguments are strings)
    f = hints.extract_source("def q(a, b):\n    return a[:5] + str(b)\n", "q", string_args=["a"])
    assert [a.name for a in f.string_arguments] == ["a"]


def test_extract_from_a_live_function():
    def udf(s: str) -> int:
        return len(s)
    f = hints.extract(udf, name="my_udf")
    assert f.name == "my_udf" and f.string_arguments[0].operations == ["len"]


def test_features_are_json():
    for fn in ("extractday", "jsort", "converttoeuro", "filterstopwords", "projectid"):
        json.dumps(hints.prompt_input(features(fn)))


# --- validation -------------------------------------------------------------------------------
def test_valid_hints_pass_unchanged():
    f = features("extractday")
    raw = {"shapes": {"arg": r"\d{4}-\d{2}-\d{2}"}}
    assert hints.validate(f, raw) == (raw, [])
    f = features("jsort")
    raw = {"types": ["list[str]", "list[list[str]]", "dict[str,str]"]}
    assert hints.validate(f, raw) == (raw, [])


def test_malformed_types_are_dropped():
    out, rejected = hints.validate(features("jsort"), {"types": ["list[str", "list[int]", "dict[str,str]"]})
    assert out == {"types": ["dict[str,str]"]} and len(rejected) == 2


def test_at_most_three_types():
    out, rejected = hints.validate(features("jsort"),
                                   {"types": ["list[str]", "dict[str,str]", "list[list[str]]", "list[dict[str,str]]"]})
    assert out["types"] == ["list[str]", "dict[str,str]", "list[list[str]]"] and len(rejected) == 1


def test_types_need_json_loads():
    out, rejected = hints.validate(features("extractday"), {"types": ["list[str]"]})
    assert out == {} and rejected


def test_shapes_must_be_fixed_width_and_for_a_string_argument():
    out, rejected = hints.validate(features("extractday"),
                                   {"shapes": {"arg": [r"\d{4}-\d{2}-\d{2}", r"\d+-\d+", r".*"], "self": r"\d"}})
    assert out == {"shapes": {"arg": [r"\d{4}-\d{2}-\d{2}"]}} and len(rejected) == 3


def test_hot_keys_must_be_keys_of_a_read_only_structure():
    out, rejected = hints.validate(features("filterstopwords"),
                                   {"hot_keys": {"the": 0.06, "of": 0.04, "nope": 0.01, "a": 2}})
    assert out == {"hot_keys": {"the": 0.06, "of": 0.04}} and len(rejected) == 2
    out, rejected = hints.validate(features("grows"), {"hot_keys": {"x": 0.5}})
    assert out == {} and rejected


def test_unknown_hint_kind():
    out, rejected = hints.validate(features("extractday"), {"colour": "blue"})
    assert out == {} and rejected


def test_hints_for_with_a_predictor():
    def udf(jval: str) -> int:
        import json
        return len(json.loads(jval))
    f, out, rejected = hints.hints_for(udf, Table({"udf": {"types": ["list[str]"], "shapes": {"jval": "["}}}))
    assert f.calls_to("json.loads") and out == {"types": ["list[str]"]} and len(rejected) == 1


def test_file_predictor_reads_the_extension_predictions():
    path = os.path.join(os.path.dirname(__file__), "..", "benchmarking", "UDFBench", "extension", "predictions.json")
    p = hints.FilePredictor(path)
    assert not any(k.startswith("_") for k in p.table)
    f = features("extractday")
    assert hints.validate(f, p.predict(f)) == ({"shapes": {"arg": r"\d{4}-\d{2}-\d{2}"}}, [])
