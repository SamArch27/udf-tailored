"""Generate a self-contained `<udf>_bench.cpp` (UDF + DuckDB vectorized wrapper + main)."""
import json
import os
import hipy
import hipy.compiler
import hipy.lib.builtins
import hipy.cppbackend as cppbackend
from hipy.speculative import compile_typed

here = os.path.dirname(os.path.abspath(__file__))


@hipy.compiled_function
def extractyear(arg: str):
    if arg:
        try:
            return int(arg[:arg.find('-')])
        except:
            return -1
    else:
        return None


def jsonparse_q14(json_content: str, key1: str) -> str:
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


def dump(fn, name, arg_types):
    module = hipy.compiler.compile(fn, arg_types, fallback=False, debug=False)
    out = os.path.join(here, f"{name}_bench.cpp")
    cppbackend.write_duckdb_bench(name, module, out, release=True)
    print("wrote", out)


def dump_typed(pyfunc, shape, arg_types):
    """A UDF whose json.loads results are speculated to have `shape` (hipy.speculative.compile_typed):
    the bench's DuckDB wrapper runs the original Python function on the rows where the data turns
    out to be something else. The SQL function is named `<pyfunc name>__typed`."""
    typed = compile_typed(pyfunc, shape)
    dump(typed, typed.pyfunc.__name__, arg_types)


if __name__ == "__main__":
    str_type = hipy.lib.builtins.str.__hipy_create_type__()
    dump(extractyear, "extractyear", [str_type])
    dump_typed(jsonparse_q14, "list[dict[str,str]]", [str_type, str_type])
