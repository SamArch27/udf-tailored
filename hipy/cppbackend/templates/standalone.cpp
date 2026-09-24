#define PY_ENABLED {{py_enabled}}
#define ARROW_ENABLED {{arrow_enabled}}
#define NUMPY_ENABLED {{numpy_enabled}}
// pybind11 is always included ahead of builtin.h (regardless of PY_ENABLED)
// so that builtin::to_py()/the python-fallback machinery can reference
// py::object unconditionally; the fallback path is how HiPy recovers when
// a compiled UDF hits an error with no enclosing try/except.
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
    arrow::compute::Initialize();
    #endif
    {{global_py_init}}
    {{fn}}();
    {{global_py_deinit}}

    return 0;
}
