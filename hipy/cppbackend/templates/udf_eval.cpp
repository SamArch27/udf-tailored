#define PY_ENABLED {{py_enabled}}
#define ARROW_ENABLED {{arrow_enabled}}
#define NUMPY_ENABLED {{numpy_enabled}}
// pybind11 is always included ahead of builtin.h (regardless of PY_ENABLED)
// since builtin.h and its callers may reference py::object unconditionally
// (PythonCall/PyGetAttr ops, opaque-object interop, etc.).
#include<pybind11/embed.h>
namespace py = pybind11;
#include "builtin.h"
#if ARROW_ENABLED==1
#include "builtin_arrow.h"
#endif
#if NUMPY_ENABLED==1
#include "builtin_numpy.h"
#endif
#include <iostream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <chrono>
{{global_constants}}
{{global_py_decl}}


{{method_definitions}}
int main(){
    #if PY_ENABLED==1
    py::scoped_interpreter guard{};
    auto mainModule=py::module_::import("__main__");
    {{init_python}}
    #endif
    #if ARROW_ENABLED==1
    arrow::py::import_pyarrow();
    #endif
        {{global_py_init}}
    {{res_builder_type}} res_builder;
    auto table=builtin::tabular::load("{{data_file}}");
    auto start = std::chrono::high_resolution_clock::now();
    table->iterateBatches([&](auto batch){
        {{column_accessors}}
        for (int i=0;i<batch->num_rows();i++){
            res_builder.append({{fn}}({{column_vals}}));
        }
    });
        auto end = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double> duration = end - start;

        // Hand-rolled two-field JSON object writer, replacing nlohmann's
        // json/dump(4) (removed along with json.h -- see builtin.h's
        // simdjson migration). Only two fixed fields, so there's no need
        // for a general serializer: "runtime" is a plain finite double
        // (std::chrono::duration::count(), never NaN/Inf) written with
        // enough precision to round-trip, and "res" is an arbitrary
        // string that must be JSON-escaped, for which this reuses
        // builtin::json_escape_string_into -- the same escaper
        // json_dumps_str_escape/json_dumps_list_str use -- so this stays
        // in lockstep with HiPy's own json.dumps() escaping rather than
        // drifting from it.
        std::ostringstream runtime_stream;
        runtime_stream << std::setprecision(17) << duration.count();
        std::string res_escaped;
        builtin::json_escape_string_into(res_escaped, res_builder.build()->getData()->ToString());
        std::cout << "{\n    \"runtime\": " << runtime_stream.str()
                   << ",\n    \"res\": " << res_escaped << "\n}" << std::endl;
    {{global_py_deinit}}

    return 0;
}