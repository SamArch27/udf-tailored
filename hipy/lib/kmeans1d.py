__HIPY_MODULE__ = "kmeans1d"

# k-means on a list of floats, implemented in C++ (builtin::kmeans1d_labels, cppbackend/builtin.h):
# what UDFBench's kmeans_iterative / kmeans_recursive do per group with scikit-learn's KMeans.
# The plain-Python module of the same name (benchmarking/UDFBench/extension/kmeans1d.py) is the
# CPython counterpart.
import hipy
import sys
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])


@hipy.compiled_function
def labels(values, k, max_iter, tol, max_fits):
    return intrinsics.call_builtin("kmeans1d.labels", intrinsics.create_type(list, int),
                                   [values, k, max_iter, tol, max_fits])
