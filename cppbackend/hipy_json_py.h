// The parsed JSON document of a row, as the Python objects json.loads would return for it: what
// the DuckDB wrapper hands to the CPython fallback of a typed UDF (hipy/cppbackend's
// generate_duckdb_wrapper, hipy/compiler.py's _FALLBACK_HELPER), so that a row the typed code
// gave up on is not parsed a second time. Only for Python-enabled builds (pybind11 included).
//
// Exactly json.loads's result or nothing: json_to_py returns nullptr -- and the fallback then
// calls the real json.loads -- for anything it cannot build the same way. simdjson already
// refused, before this, what Python parses differently or not at all (NaN/Infinity, integers
// wider than 64 bits, numbers out of double range, lone surrogates, a byte-order mark); left
// here: control characters in a string, which json.loads (strict) rejects and simdjson accepts.
#pragma once
#include <Python.h>
#include <string_view>
#include "simdjson.h"

namespace builtin {

    inline PyObject* json_str_to_py(std::string_view v) {
        for (unsigned char ch : v)
            if (ch < 0x20) return nullptr;          // (json.loads, strict: "Invalid control character")
        return PyUnicode_DecodeUTF8(v.data(), static_cast<Py_ssize_t>(v.size()), nullptr);
    }

    // A new reference, or nullptr (no Python error left set) when the result could differ.
    inline PyObject* json_to_py(simdjson::dom::element e) {
        using T = simdjson::dom::element_type;
        switch (e.type()) {
            case T::NULL_VALUE: Py_RETURN_NONE;
            case T::BOOL: if (e.get_bool().value_unsafe()) Py_RETURN_TRUE; Py_RETURN_FALSE;
            case T::INT64: return PyLong_FromLongLong(e.get_int64().value_unsafe());
            case T::UINT64: return PyLong_FromUnsignedLongLong(e.get_uint64().value_unsafe());
            case T::DOUBLE: return PyFloat_FromDouble(e.get_double().value_unsafe());
            case T::STRING: {
                PyObject* o = json_str_to_py(e.get_string().value_unsafe());
                if (o == nullptr) PyErr_Clear();
                return o;
            }
            case T::ARRAY: {
                simdjson::dom::array a = e.get_array().value_unsafe();
                PyObject* list = PyList_New(static_cast<Py_ssize_t>(a.size()));
                if (list == nullptr) { PyErr_Clear(); return nullptr; }
                Py_ssize_t i = 0;
                for (auto x : a) {
                    PyObject* item = json_to_py(x);
                    if (item == nullptr) { Py_DECREF(list); return nullptr; }
                    PyList_SET_ITEM(list, i++, item);      // (steals the reference)
                }
                return list;
            }
            case T::OBJECT: {
                PyObject* dict = PyDict_New();
                if (dict == nullptr) { PyErr_Clear(); return nullptr; }
                // (in document order; a repeated key keeps its first position and its last value,
                // as json.loads's dict(pairs) does)
                simdjson::dom::object obj = e.get_object().value_unsafe();     // (a copy: not the temporary's)
                for (auto kv : obj) {
                    PyObject* k = json_str_to_py(kv.key);
                    if (k == nullptr) { PyErr_Clear(); Py_DECREF(dict); return nullptr; }
                    PyObject* v = json_to_py(kv.value);
                    if (v == nullptr) { Py_DECREF(k); Py_DECREF(dict); return nullptr; }
                    const int err = PyDict_SetItem(dict, k, v);
                    Py_DECREF(k);
                    Py_DECREF(v);
                    if (err != 0) { PyErr_Clear(); Py_DECREF(dict); return nullptr; }
                }
                return dict;
            }
        }
        return nullptr;
    }

}
