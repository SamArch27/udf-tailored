import os
import hipy
import hipy.compiler
import hipy.lib.builtins
import hipy.lib.json
import hipy.cppbackend as cppbackend
import json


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


if __name__ == "__main__":
    str_type = hipy.lib.builtins.str.__hipy_create_type__()
    module = hipy.compiler.compile(clean, [str_type], fallback=False, debug=False)
    params = cppbackend.CPPBackend("clean", module, release=True).run()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clean_generated.h")
    with open(out_path, "w") as f:
        f.write("#pragma once\n")
        f.write(params["global_constants"] + "\n")
        f.write(params["global_py_decl"] + "\n")
        f.write(params["method_definitions"])
