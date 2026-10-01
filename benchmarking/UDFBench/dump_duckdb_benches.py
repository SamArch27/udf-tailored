"""Generate a self-contained `<udf>_bench.cpp` (UDF + DuckDB vectorized wrapper + main)."""
import os
import hipy
import hipy.compiler
import hipy.lib.builtins
import hipy.cppbackend as cppbackend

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


def dump(fn, name, arg_types):
    module = hipy.compiler.compile(fn, arg_types, fallback=False, debug=False)
    out = os.path.join(here, f"{name}_bench.cpp")
    cppbackend.write_duckdb_bench(name, module, out, release=True)
    print("wrote", out)


if __name__ == "__main__":
    str_type = hipy.lib.builtins.str.__hipy_create_type__()
    dump(extractyear, "extractyear", [str_type])
