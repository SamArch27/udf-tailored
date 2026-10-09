# ---------------------------------------------------------------------
# The UDFBench JSON UDFs, exactly as in UDFBench's DuckDB engine
# (engines/duckdb/udfs/scalar/*.py; only the unused `self` parameter is dropped), and how each
# one is registered there (engines/duckdb/queries/exec.py) and speculated on here.
#
# These are the reference: the differential harness (run.py) registers each of them as a
# native DuckDB Python UDF and compares that, row by row, with the compiled one.
# ---------------------------------------------------------------------
import json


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


def jsoncount(jval: str) -> int:
    try:
        if jval[0] == '[':
            tot_json = json.loads(jval)
            return int(len(tot_json))
        else:
            return 1
    except:
        return None


def jsort(jval: str) -> str:
    try:
        return json.dumps(sorted(json.loads(jval)))
    except:
        return "[]"


def jsortvalues(jval: str) -> str:
    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    try:
        return json.dumps([sortname(name) for name in json.loads(jval)])
    except:
        return "[]"


def removeshortterms(jval: str) -> str:
    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    try:
        return json.dumps([removeshortwords(name) for name in json.loads(jval)])
    except:
        return "[]"


def jaccard(arg1: str, arg2: str) -> float:
    if arg1 is not None and arg2 is not None:
        try:
            r = json.loads(arg1)
            s = json.loads(arg2)
            rset = set([tuple(x) if type(x) == list else x for x in r])
            sset = set([tuple(x) if type(x) == list else x for x in s])
            return float(len(rset & sset)) / (len(rset | sset))
        except:
            return None
    else:
        return None


def clean(val: str) -> str:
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

    if val:
        try:
            return cleanpy(val)
        except:
            return "[]"
    else:
        return None


class Config:
    """One differential run: a UDF, the SQL signature UDFBench registers it with, the type the
    json.loads results are speculated to have, and which corpus columns feed its arguments
    ("doc": a JSON-ish text, "key": a dict key)."""

    def __init__(self, name, fn, args, ret, shape, arg_kinds):
        self.name, self.fn, self.args, self.ret, self.shape, self.arg_kinds = name, fn, args, ret, shape, arg_kinds


CONFIGS = {c.name: c for c in [
    Config("jsonparse_list", jsonparse, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[dict[str,str]]", ["doc", "key"]),
    Config("jsonparse_dict", jsonparse, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("jsoncount", jsoncount, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("jsort", jsort, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("jsortvalues", jsortvalues, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("removeshortterms", removeshortterms, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("clean", clean, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    # (jaccard on list[list[str]] does not compile: tuple(x) of a runtime-length list has no
    # HiPy representation -- see test/udfbench/test_jaccard.py. Such rows fall back to CPython.)
    Config("jaccard", jaccard, ["VARCHAR", "VARCHAR"], "DOUBLE", "list[str]", ["doc", "doc"]),
]}


# ---------------------------------------------------------------------
# Probes: small UDFs (not from UDFBench) that each exercise one thing a typed JSON handle or a
# guarded string operation can do, so the fuzzer covers them too: every way of reading a list
# or dict handle, nested shapes, static type tests, and the string operations whose compiled
# form is ASCII-only. Each catches its own exceptions (like the UDFBench UDFs do), except the
# two `_raises` ones, which check that an error stays an error.
# ---------------------------------------------------------------------
def probe_first(doc: str) -> str:
    try:
        for x in json.loads(doc):
            return x
        return "empty"
    except:
        return "error"


def probe_index(doc: str) -> str:
    try:
        data = json.loads(doc)
        return data[0] + "|" + data[-1] + "|" + data[1]
    except:
        return "error"


def probe_index_raises(doc: str) -> str:
    data = json.loads(doc)
    return data[0]


def probe_slice(doc: str) -> str:
    try:
        data = json.loads(doc)
        return "|".join(data[1:3]) + "/" + "|".join(data[:2]) + "/" + "|".join(data[-2:]) + "/" + "|".join(data[3:1]) \
            + "/" + "|".join(data[1:-1]) + "/" + "|".join(data[-100:100])
    except:
        return "error"


def probe_contains(doc: str, key: str) -> int:
    try:
        data = json.loads(doc)
        if key in data:
            return 1
        return 0
    except:
        return -1


def probe_truth(doc: str) -> int:
    try:
        data = json.loads(doc)
        if data:
            return 1
        return 0
    except:
        return -1


def probe_root_type(doc: str) -> int:
    try:
        data = json.loads(doc)
        if isinstance(data, list):
            return 1
        elif isinstance(data, dict):
            return 2
        else:
            return 3
    except:
        return -1


def probe_element_type(doc: str) -> int:
    try:
        n = 0
        for item in json.loads(doc):
            if isinstance(item, dict):
                n = n + 1
            elif type(item) == list:
                n = n + 100
            else:
                n = n + 10000
        return n
    except:
        return -1


def probe_is_none(doc: str) -> int:
    try:
        n = 0
        for item in json.loads(doc):
            if item is None:
                n = n + 1
            if item is not None:
                n = n + 100
        return n
    except:
        return -1


def probe_count_key(doc: str, key: str) -> int:
    try:
        n = 0
        for item in json.loads(doc):
            if key in item:
                n = n + 1
        return n
    except:
        return -1


def probe_all_values(doc: str, key: str) -> str:
    try:
        out = ""
        for item in json.loads(doc):
            v = item.get(key, "?")
            out = out + v + ";"
        return out
    except:
        return "error"


def probe_dict_len(doc: str) -> int:
    try:
        return len(json.loads(doc))
    except:
        return -1


def probe_dict_keys(doc: str) -> str:
    try:
        data = json.loads(doc)
        return ",".join([k for k in data]) + "/" + ",".join(data.keys())
    except:
        return "error"


def probe_dict_values(doc: str) -> str:
    try:
        return ",".join(json.loads(doc).values())
    except:
        return "error"


def probe_dict_items(doc: str) -> str:
    try:
        out = ""
        for k, v in json.loads(doc).items():
            out = out + k + "=" + v + ";"
        return out
    except:
        return "error"


def probe_dict_getitem(doc: str, key: str) -> str:
    try:
        return json.loads(doc)[key]
    except:
        return "error"


def probe_dict_getitem_raises(doc: str, key: str) -> str:
    return json.loads(doc)[key]


def probe_dict_get_default(doc: str, key: str) -> str:
    try:
        return json.loads(doc).get(key, "default")
    except:
        return "error"


def probe_nested_lists(doc: str) -> int:
    try:
        n = 0
        for inner in json.loads(doc):
            n = n + 1000
            for s in inner:
                n = n + len(s)
        return n
    except:
        return -1


def probe_dict_of_lists(doc: str, key: str) -> str:
    try:
        data = json.loads(doc)
        if key in data:
            return "|".join(data[key])
        return "missing"
    except:
        return "error"


def probe_list_of_dict_of_lists(doc: str, key: str) -> int:
    try:
        n = 0
        for item in json.loads(doc):
            if key in item:
                n = n + len(item[key])
            for k in item:
                n = n + 1000
        return n
    except:
        return -1


def probe_str_len(doc: str) -> int:
    try:
        n = 0
        for s in json.loads(doc):
            n = n + len(s)
        return n
    except:
        return -1


def probe_str_upper(doc: str) -> str:
    try:
        return ",".join([s.upper() + s.lower() for s in json.loads(doc)])
    except:
        return "error"


def probe_str_strip(doc: str) -> str:
    try:
        return "|".join([s.strip() + "/" + s.rstrip() for s in json.loads(doc)])
    except:
        return "error"


def probe_str_split(doc: str) -> str:
    try:
        return "|".join(["/".join(s.split()) + "#" + "/".join(s.split("a")) for s in json.loads(doc)])
    except:
        return "error"


def probe_str_find(doc: str) -> int:
    try:
        n = 0
        for s in json.loads(doc):
            n = n + s.find("a") + 10 * s.rfind("b") + 100 * s.count("a")
        return n
    except:
        return -1


def probe_str_index(doc: str) -> str:
    try:
        out = ""
        for s in json.loads(doc):
            out = out + s[0] + s[-1] + s[1:3] + s[:2] + s[2:] + "," + s[-2:] + s[3:1] + s[1:-1] + s[-100:100] + "|"
        return out
    except:
        return "error"


def probe_str_chars(doc: str) -> int:
    try:
        n = 0
        for s in json.loads(doc):
            for ch in s:
                n = n + 1
                if ch == "a":
                    n = n + 1000
        return n
    except:
        return -1


def probe_str_misc(doc: str) -> str:
    try:
        out = ""
        for s in json.loads(doc):
            if s.startswith("a") or s.endswith("b") or "c" in s:
                out = out + s.replace("a", "bb") + "<"
            if s < "m":
                out = out + "lt"
            out = out + "|"
        return out
    except:
        return "error"


def probe_arith(doc: str) -> int:
    try:
        data = json.loads(doc)
        a = len(data) - 3
        b = len(data[0]) - 2
        return (a // b) * 1000 + (a % b)
    except:
        return -99999


def probe_copies(doc: str) -> str:
    try:
        data = json.loads(doc)
        l = list(data)
        l.append("x")
        l.sort()
        m = [s for s in data]
        return "|".join(l) + "/" + str(len(set(data))) + "/" + "|".join(sorted(data)) + "/" + str(len(m) + len(data))
    except:
        return "error"


def probe_int(doc: str) -> int:
    def parse(s):
        try:
            return int(s) % 1000 + 1000000
        except:
            return 1
    n = 0
    for s in json.loads(doc):
        n = n + parse(s)
    return n


# A value that may be None (HiPy has no Optional type: only a None that is returned as is stays
# on the compiled path, every other one is a row for CPython).
def probe_none_test(doc: str, key: str) -> str:
    try:
        for item in json.loads(doc):
            v = item.get(key)
            if v is None:
                return "missing"
            return v
        return "empty"
    except:
        return "error"


def probe_none_dropped(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        v = d.get(key)
        return "n" + str(len(d))
    except:
        return "error"


def probe_none_used(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        return d.get(key) + "!"
    except:
        return "error"


def probe_none_first_present(doc: str, key: str) -> str:
    try:
        for item in json.loads(doc):
            v = item.get(key)
            if v:
                return v
        return None
    except:
        return "error"


def probe_none_eq(doc: str, key: str) -> int:
    try:
        d = json.loads(doc)
        if d.get(key) == "":
            return 1
        if d.get(key) is not None:
            return 2
        return 3
    except:
        return -1


def probe_none_variable(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        res = None
        if key in d:
            res = d[key]
        return res
    except:
        return "error"


def probe_none_helper(doc: str, key: str) -> str:
    def lookup(d, k):
        return d.get(k)
    try:
        return lookup(json.loads(doc), key)
    except:
        return "error"


def probe_none_helper_used(doc: str, key: str) -> str:
    def lookup(d, k):
        return d.get(k)
    try:
        v = lookup(json.loads(doc), key)
        if v is None:
            return "missing"
        return v
    except:
        return "error"


def probe_none_paths(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        if len(d) == 0:
            return None
        if key in d:
            return d.get(key)
        return d.get("value")
    except:
        return None


def probe_none_handle(doc: str, key: str) -> int:
    try:
        d = json.loads(doc)
        v = d.get(key)
        if v is None:
            return -1
        return len(v)
    except:
        return -2


def probe_none_second(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        v = d.get(key)
        w = d.get("value")
        if v is None:
            return w
        return v
    except:
        return "error"


# and / or: the right operand is only evaluated when Python evaluates it, and the result is the
# operand that decided, not a bool.
def probe_bool_ops(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        a = d.get(key) or "dflt"
        b = d.get("value") and key
        c = len(d) > 0 and len(key) > 0 and key[0] == "v"
        out = a + "|" + str(c)
        if b:
            out = out + "|" + b
        if not d.get(key) or len(key) > 3 and key[3] == "u":
            out = out + "|x"
        return out
    except:
        return "error"


def probe_short_circuit(doc: str) -> int:
    try:
        data = json.loads(doc)
        n = 0
        if len(data) > 0 and data[0] == "a":
            n = n + 1
        if len(data) == 0 or data[-1] != "":
            n = n + 10
        if data and data[0] and data[0][0] == "a":
            n = n + 100
        return n
    except:
        return -1


def probe_or_default(doc: str, key: str) -> str:
    try:
        out = ""
        for item in json.loads(doc):
            out = out + (item.get(key) or item.get("value") or "?") + ","
        return out
    except:
        return "error"


def probe_step_slices(doc: str) -> str:
    try:
        data = json.loads(doc)
        s = data[0]
        l = list(data)
        return s[::-1] + "|" + s[::2] + "|" + s[1:-1:2] + "|" + ",".join(l[::-1]) + "|" + ",".join(l[::3])
    except:
        return "error"


def probe_repr(doc: str) -> str:
    try:
        data = json.loads(doc)
        l = list(data)
        return str(l) + repr(data[0]) + str((data[0], len(l)))
    except:
        return "error"


def probe_ord_chr(doc: str) -> str:
    try:
        out = ""
        for s in json.loads(doc):
            out = out + chr(ord(s) + 1) + str(ord(s))
        return out
    except:
        return "error"


def probe_replace_split(doc: str, key: str) -> str:
    try:
        out = ""
        for s in json.loads(doc):
            out = out + s.replace(key, key + key) + "|" + s.replace("a", "") + "|" + str(s.count(key))
            out = out + "|" + str(len(s.split(key))) + ";"
        return out
    except:
        return "error"


def probe_int_overflow(doc: str) -> int:
    try:
        n = 1
        for s in json.loads(doc):
            n = n * (len(s) + 1000003) - len(s)
        return n % 1000000007
    except:
        return -1


def probe_dict_order(doc: str) -> str:
    try:
        counts = {}
        for s in json.loads(doc):
            counts[s] = counts.get(s, 0) + 1
        out = ""
        for k in counts:
            out = out + k + ":" + str(counts[k]) + ","
        return out
    except:
        return "error"


def probe_float_text(doc: str) -> str:
    try:
        data = json.loads(doc)
        a = len(data)
        b = len(data[0]) + 1
        return (str(a / b) + "|" + str(a * 1.1) + "|" + str(int(a / b)) + "|" + str(a * 1e15 * b) + "|"
                + str(-a / b) + "|" + str(-a) + "|" + str(a * 0.1 * b) + "|" + str(a / 1e7 / b))
    except:
        return "error"


for _c in [
    Config("probe_bool_ops", probe_bool_ops, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_short_circuit", probe_short_circuit, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_or_default", probe_or_default, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[dict[str,str]]", ["doc", "key"]),
    Config("probe_step_slices", probe_step_slices, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_repr", probe_repr, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_ord_chr", probe_ord_chr, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_replace_split", probe_replace_split, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[str]", ["doc", "key"]),
    Config("probe_int_overflow", probe_int_overflow, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_dict_order", probe_dict_order, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_float_text", probe_float_text, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_none_test", probe_none_test, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[dict[str,str]]", ["doc", "key"]),
    Config("probe_none_dropped", probe_none_dropped, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_used", probe_none_used, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_first_present", probe_none_first_present, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[dict[str,str]]", ["doc", "key"]),
    Config("probe_none_eq", probe_none_eq, ["VARCHAR", "VARCHAR"], "BIGINT", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_variable", probe_none_variable, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_helper", probe_none_helper, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_helper_used", probe_none_helper_used, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_paths", probe_none_paths, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_none_handle", probe_none_handle, ["VARCHAR", "VARCHAR"], "BIGINT", "dict[str,list[str]]", ["doc", "key"]),
    Config("probe_none_second", probe_none_second, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_copies", probe_copies, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_int", probe_int, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_first", probe_first, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_index", probe_index, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_index_raises", probe_index_raises, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_slice", probe_slice, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_contains", probe_contains, ["VARCHAR", "VARCHAR"], "BIGINT", "list[str]", ["doc", "key"]),
    Config("probe_truth_list", probe_truth, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_truth_dict", probe_truth, ["VARCHAR"], "BIGINT", "dict[str,str]", ["doc"]),
    Config("probe_root_type_list", probe_root_type, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_root_type_dict", probe_root_type, ["VARCHAR"], "BIGINT", "dict[str,str]", ["doc"]),
    Config("probe_element_type_dict", probe_element_type, ["VARCHAR"], "BIGINT", "list[dict[str,str]]", ["doc"]),
    Config("probe_element_type_list", probe_element_type, ["VARCHAR"], "BIGINT", "list[list[str]]", ["doc"]),
    Config("probe_element_type_str", probe_element_type, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_is_none", probe_is_none, ["VARCHAR"], "BIGINT", "list[dict[str,str]]", ["doc"]),
    Config("probe_count_key", probe_count_key, ["VARCHAR", "VARCHAR"], "BIGINT", "list[dict[str,str]]", ["doc", "key"]),
    Config("probe_all_values", probe_all_values, ["VARCHAR", "VARCHAR"], "VARCHAR", "list[dict[str,str]]", ["doc", "key"]),
    Config("probe_dict_len", probe_dict_len, ["VARCHAR"], "BIGINT", "dict[str,str]", ["doc"]),
    Config("probe_list_len", probe_dict_len, ["VARCHAR"], "BIGINT", "list[dict[str,str]]", ["doc"]),
    Config("probe_dict_keys", probe_dict_keys, ["VARCHAR"], "VARCHAR", "dict[str,str]", ["doc"]),
    Config("probe_dict_values", probe_dict_values, ["VARCHAR"], "VARCHAR", "dict[str,str]", ["doc"]),
    Config("probe_dict_items", probe_dict_items, ["VARCHAR"], "VARCHAR", "dict[str,str]", ["doc"]),
    Config("probe_dict_getitem", probe_dict_getitem, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_dict_getitem_raises", probe_dict_getitem_raises, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_dict_get_default", probe_dict_get_default, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,str]", ["doc", "key"]),
    Config("probe_nested_lists", probe_nested_lists, ["VARCHAR"], "BIGINT", "list[list[str]]", ["doc"]),
    Config("probe_dict_of_lists", probe_dict_of_lists, ["VARCHAR", "VARCHAR"], "VARCHAR", "dict[str,list[str]]", ["doc", "key"]),
    Config("probe_list_of_dict_of_lists", probe_list_of_dict_of_lists, ["VARCHAR", "VARCHAR"], "BIGINT", "list[dict[str,list[str]]]", ["doc", "key"]),
    Config("probe_str_len", probe_str_len, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_str_upper", probe_str_upper, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_str_strip", probe_str_strip, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_str_split", probe_str_split, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_str_find", probe_str_find, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_str_index", probe_str_index, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_str_chars", probe_str_chars, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
    Config("probe_str_misc", probe_str_misc, ["VARCHAR"], "VARCHAR", "list[str]", ["doc"]),
    Config("probe_arith", probe_arith, ["VARCHAR"], "BIGINT", "list[str]", ["doc"]),
]:
    CONFIGS[_c.name] = _c
