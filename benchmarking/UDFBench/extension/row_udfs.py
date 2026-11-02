# UDFBench's per-row table functions, one row at a time.
#
# combinations, strsplitv, extractkeys, jsonparse and extractfromdate are registered by UDFBench
# as Python functions DuckDB calls on a batch (an Arrow array) or a row at a time, returning a
# list or a struct per row: scalar functions in all but name. Each is the per-row function
# UDFBench writes inside the batch loop, twice:
#
#   <name>_py   the original, verbatim (only taken out of the batch loop: `str(x)` /
#               `.as_py()` / `is_valid` are what the loop applied to each row): CPython's answer,
#               and the fallback of the compiled function;
#   <name>      the same function as HiPy compiles it. The differences, each noted below, are
#               only where the original uses something HiPy has no counterpart for: a generator
#               (built as a list instead), a dict standing for a struct (a tuple, in field
#               order), a None inside a list (handed to CPython).
#
# build_extension.py compiles <name> into the extension like the scalar UDFs (with the same
# variants and predicted types), registered as a scalar function returning LIST / STRUCT.
import itertools
import json

import kmeans1d

from hipy.intrinsics import request_fallback

# (sql name, function, [argument SQL types], return SQL type, struct fields or None)
ROW_UDFS = [
    ("combinations", "combinations", ["VARCHAR", "BIGINT"], "VARCHAR[]", None),
    ("strsplitv", "strsplitv", ["VARCHAR"], "STRUCT", [("term", "VARCHAR[]")]),
    ("extractkeys", "extractkeys", ["VARCHAR", "VARCHAR", "VARCHAR"], "STRUCT",
     [("key1", "VARCHAR"), ("key2", "VARCHAR")]),
    ("jsonparse", "jsonparse", ["VARCHAR", "VARCHAR", "VARCHAR"], "STRUCT",
     [("publicationdoi", "VARCHAR"), ("fundinginfo", "VARCHAR")]),
    ("extractfromdate", "extractfromdate", ["VARCHAR"], "STRUCT",
     [("year", "DOUBLE"), ("month", "DOUBLE"), ("day", "DOUBLE")]),
    ("kmeans_iterative_labels", "kmeans_iterative_labels", ["DOUBLE[]", "BIGINT"], "BIGINT[]", None),
    ("kmeans_recursive_labels", "kmeans_recursive_labels", ["DOUBLE[]", "BIGINT"], "BIGINT[]", None),
]


# --- U32 combinations --------------------------------------------------------------------------
def combinations_py(jval: str, N: int):
    def jcombinations(jval, N=2):
        if jval:
            try:
                name_list = json.loads(str(jval))
                for name_per in itertools.combinations(name_list, int(N)):
                    yield json.dumps([name_per_i for name_per_i in name_per])
            except:
                yield('[]')
        else:
            yield None
    return [y for y in jcombinations(str(jval), N)]


def combinations(jval: str, N: int) -> list:
    # (the generator built as a list; once json.loads succeeds nothing in the loop can raise)
    if jval:
        try:
            name_list = json.loads(jval)
            out = []
            for name_per in itertools.combinations(name_list, int(N)):
                out.append(json.dumps([name_per_i for name_per_i in name_per]))
            return out
        except:
            return ['[]']
    else:
        request_fallback()      # ([None]: a list holding None)
        return ['[]']


# --- U34 strsplitv -----------------------------------------------------------------------------
def strsplitv_py(val: str):
    def strsplitv_loc(val):
        try:
            return val.split()
        except:
            return []
    return {"term": strsplitv_loc(str(val))}


def strsplitv(val: str) -> tuple:
    # (strsplitv_loc inlined: str.split() of a str cannot raise, so its except is dead)
    return (val.split(),)


# --- U33 extractkeys ---------------------------------------------------------------------------
def extractkeys_py(jval: str, key1: str, key2: str):
    def extractkeys(jval, key1, key2):
        try:
            data = json.loads(jval)

            if isinstance(data, list):
                for item in data:
                    return ({"key1": item.get(key1), "key2": item.get(key2)})
            elif isinstance(data, dict):
                return ({"key1": data.get(key1), "key2": data.get(key2)})
            else:
                return ({"key1": None, "key2": None})
        except:
            return ({"key1": None, "key2": None})
    return extractkeys(str(jval), str(key1), str(key2))


def extractkeys(jval: str, key1: str, key2: str) -> tuple:
    try:
        data = json.loads(jval)

        if isinstance(data, list):
            for item in data:
                return (item.get(key1), item.get(key2))
        elif isinstance(data, dict):
            return (data.get(key1), data.get(key2))
        else:
            request_fallback()  # ({key1: None, key2: None})
            return ('', '')
    except:
        request_fallback()      # ({key1: None, key2: None})
        return ('', '')


# --- U31 jsonparse -----------------------------------------------------------------------------
def jsonparse_py(json_content: str, key1: str, key2: str):
    try:
        data = json.loads(json_content)
        if isinstance(data, list):
            for item in data:
                return (item.get(key1), item.get(key2))
        elif isinstance(data, dict):
                return (data.get(key1), data.get(key2))
        else:
            return (None, None)
    except:
        return (None, None)


def jsonparse(json_content: str, key1: str, key2: str) -> tuple:
    try:
        data = json.loads(json_content)
        if isinstance(data, list):
            for item in data:
                return (item.get(key1), item.get(key2))
        elif isinstance(data, dict):
            return (data.get(key1), data.get(key2))
        else:
            request_fallback()  # ((None, None))
            return ('', '')
    except:
        request_fallback()      # ((None, None))
        return ('', '')


# --- U30 extractfromdate -----------------------------------------------------------------------
def extractfromdate_py(arg: str):
    def extractdate(arg):
        try:
            return {"year": int(arg[:arg.find('-')]),
                    "month": int(arg[arg.find('-')+1:arg.rfind('-')]),
                    "day": int(arg[arg.rfind('-')+1:])
            }
        except:
            return {"year": -1,
                    "month": -1,
                    "day": -1
            }
    return extractdate(str(arg))


def extractfromdate(arg: str) -> tuple:
    try:
        return (int(arg[:arg.find('-')]),
                int(arg[arg.find('-')+1:arg.rfind('-')]),
                int(arg[arg.rfind('-')+1:]))
    except:
        return (-1, -1, -1)


# --- U36 / U37 kmeans_iterative, kmeans_recursive ------------------------------------------------
# UDFBench runs these as table functions that execute a SQL string, then cluster one column per
# group with scikit-learn. With the SQL in the query (queries_sql/q10.sql, q11.sql: one row per
# group, its values as a list), what is left per group is the clustering: the labels of the
# values, in their order. kmeans_iterative: KMeans(max_iter=10, tol=1e-3), refit until two fits'
# centers are np.allclose, at most 10 fits; kmeans_recursive: max_iter=30, at most 11 fits.
def kmeans_iterative_labels_py(vals, k):
    return kmeans1d.labels(vals, int(k), 10, 1e-3, 10)


def kmeans_iterative_labels(vals: list, k: int) -> list:
    return kmeans1d.labels(vals, k, 10, 1e-3, 10)


def kmeans_recursive_labels_py(vals, k):
    return kmeans1d.labels(vals, int(k), 30, 1e-3, 11)


def kmeans_recursive_labels(vals: list, k: int) -> list:
    return kmeans1d.labels(vals, k, 30, 1e-3, 11)
