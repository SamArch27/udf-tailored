// Writing a compiled UDF's result -- or its Python fallback's -- into a DuckDB result vector, for
// results of nested types: LIST and STRUCT (cppbackend's generate_duckdb_wrapper; primitive
// results are written inline there). Include after builtin.h and duckdb.hpp.
#pragma once
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>
// DuckDB 2.0 split its vector API (duckdb/common/vector/*.hpp: not all of it included by duckdb.hpp)
// and made the plain accessors read-only (writes go through GetDataMutable / ValidityMutable /
// GetChildMutable; StructVector::GetEntries holds Vectors, not unique_ptrs; type member names are
// Identifiers). The accessors below are the one place that differs between 1.5 and 2.0.
#if __has_include("duckdb/common/vector/list_vector.hpp")
#define HIPY_DUCKDB2 1
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#endif

namespace hipy_duck {
    template <class T>
    inline T* out_data(duckdb::Vector& v) {
#ifdef HIPY_DUCKDB2
        return duckdb::FlatVector::GetDataMutable<T>(v);
#else
        return duckdb::FlatVector::GetData<T>(v);
#endif
    }
    inline duckdb::ValidityMask& out_validity(duckdb::Vector& v) {
#ifdef HIPY_DUCKDB2
        return duckdb::FlatVector::ValidityMutable(v);
#else
        return duckdb::FlatVector::Validity(v);
#endif
    }
    inline duckdb::Vector& struct_child(duckdb::Vector& v, duckdb::idx_t i) {
#ifdef HIPY_DUCKDB2
        return duckdb::StructVector::GetEntries(v)[i];
#else
        return *duckdb::StructVector::GetEntries(v)[i];
#endif
    }
    inline duckdb::idx_t struct_child_count(duckdb::Vector& v) { return duckdb::StructVector::GetEntries(v).size(); }
    inline std::string struct_child_name(const duckdb::LogicalType& t, duckdb::idx_t i) {
#ifdef HIPY_DUCKDB2
        return duckdb::StructType::GetChildName(t, i).GetIdentifierName();
#else
        return duckdb::StructType::GetChildName(t, i);
#endif
    }
    inline duckdb::Vector& list_child(duckdb::Vector& v) {
#ifdef HIPY_DUCKDB2
        return duckdb::ListVector::GetChildMutable(v);
#else
        return duckdb::ListVector::GetEntry(v);
#endif
    }
}

namespace hipy_duck {

    // --- a C++ value of the compiled code's types (the vector's logical type decides the cast) ---
    // A string result as DuckDB stores it: up to 12 bytes inline in the string_t itself (no copy
    // into the vector's string heap, no call into DuckDB), longer ones through AddString.
    inline duckdb::string_t to_string_t(duckdb::Vector& v, const char* data, size_t n) {
        if (n <= duckdb::string_t::INLINE_LENGTH) return duckdb::string_t(data, static_cast<uint32_t>(n));
        return duckdb::StringVector::AddString(v, data, n);
    }

    template <class T>
    concept VectorPtr = requires(const T& p) { p->begin(); p->end(); p->size(); };

    template <class T>
    struct is_tuple : std::false_type {};
    template <class... Ts>
    struct is_tuple<std::tuple<Ts...>> : std::true_type {};

    template <class T>
    inline void write_number(duckdb::Vector& v, duckdb::idx_t row, T x) {
        switch (v.GetType().id()) {
            case duckdb::LogicalTypeId::BIGINT:  out_data<int64_t>(v)[row] = static_cast<int64_t>(x); break;
            case duckdb::LogicalTypeId::INTEGER: out_data<int32_t>(v)[row] = static_cast<int32_t>(x); break;
            case duckdb::LogicalTypeId::DOUBLE:  out_data<double>(v)[row] = static_cast<double>(x); break;
            case duckdb::LogicalTypeId::FLOAT:   out_data<float>(v)[row] = static_cast<float>(x); break;
            case duckdb::LogicalTypeId::BOOLEAN: out_data<bool>(v)[row] = static_cast<bool>(x); break;
            default: throw std::runtime_error("hipy_duck::write: a number for a " + v.GetType().ToString());
        }
    }

    template <class T>
    void write(duckdb::Vector& v, duckdb::idx_t row, const T& x);

    template <class Tuple, std::size_t... I>
    inline void write_struct(duckdb::Vector& v, duckdb::idx_t row, const Tuple& t, std::index_sequence<I...>) {
        (write(struct_child(v, I), row, std::get<I>(t)), ...);
    }

    template <class T>
    void write(duckdb::Vector& v, duckdb::idx_t row, const T& x) {
        using U = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<U, std::string> || std::is_same_v<U, std::string_view>) {
            out_data<duckdb::string_t>(v)[row] = to_string_t(v, x.data(), x.size());
        } else if constexpr (std::is_arithmetic_v<U>) {
            write_number(v, row, x);
        } else if constexpr (is_tuple<U>::value) {
            write_struct(v, row, x, std::make_index_sequence<std::tuple_size_v<U>>{});
        } else if constexpr (VectorPtr<U>) {
            const duckdb::idx_t offset = duckdb::ListVector::GetListSize(v);
            const duckdb::idx_t n = x->size();
            duckdb::ListVector::Reserve(v, offset + n);
            auto& child = list_child(v);
            duckdb::idx_t i = offset;
            for (const auto& e : *x) write(child, i++, e);
            duckdb::ListVector::SetListSize(v, offset + n);
            out_data<duckdb::list_entry_t>(v)[row] = duckdb::list_entry_t(offset, n);
        } else {
            static_assert(sizeof(U) == 0, "hipy_duck::write: no DuckDB representation for this C++ type");
        }
    }

    // After `write`: a result string, or a list of strings the wrapper alone holds, gives its
    // buffers back to builtin::hipy_string_pool (see there), for the next row's strings.
    template <class T>
    void recycle(T& x) {
        using U = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<U, std::string>) {
            builtin::recycle_string(std::move(x));
        } else if constexpr (std::is_same_v<U, builtin::ref_ptr<std::vector<std::string>>>) {
            if (x && x.use_count() == 1)
                for (auto& s : *x) builtin::recycle_string(std::move(s));
        } else if constexpr (is_tuple<U>::value) {
            std::apply([](auto&... f) { (recycle(f), ...); }, x);
        }
    }

    // A NULL at `row` (a LIST also gets an empty entry, so that its offsets stay ordered).
    inline void write_null(duckdb::Vector& v, duckdb::idx_t row) {
        if (v.GetType().id() == duckdb::LogicalTypeId::LIST) {
            out_data<duckdb::list_entry_t>(v)[row] =
                duckdb::list_entry_t(duckdb::ListVector::GetListSize(v), 0);
        }
        duckdb::FlatVector::SetNull(v, row, true);
    }

    // --- a LIST argument, row by row: its elements copied into a std::vector (NULL elements are
    // not representable: the row's list is read as if they were absent; callers filter them)
    template <class Phys>
    struct ListArg {
        duckdb::UnifiedVectorFormat lists, child;
        const duckdb::list_entry_t* entries;
        const Phys* data;
        ListArg(duckdb::Vector& v, duckdb::idx_t count) {
            v.ToUnifiedFormat(count, lists);
            entries = duckdb::UnifiedVectorFormat::GetData<duckdb::list_entry_t>(lists);
            auto& c = duckdb::ListVector::GetEntry(v);
            c.ToUnifiedFormat(duckdb::ListVector::GetListSize(v), child);
            data = duckdb::UnifiedVectorFormat::GetData<Phys>(child);
        }
        template <class T>
        builtin::ref_ptr<std::vector<T>> row(duckdb::idx_t idx) const {
            const auto& e = entries[idx];
            auto out = builtin::make_ref<std::vector<T>>();
            out->reserve(e.length);
            for (duckdb::idx_t j = 0; j < e.length; j++) {
                const auto ci = child.sel->get_index(e.offset + j);
                if (!child.validity.RowIsValid(ci)) continue;
                if constexpr (std::is_same_v<Phys, duckdb::string_t>) out->emplace_back(data[ci].GetData(), data[ci].GetSize());
                else out->push_back(static_cast<T>(data[ci]));
            }
            return out;
        }
    };

    // --- a Python object (the fallback's result), converted as DuckDB converts a Python UDF's ---
    inline void write_py(duckdb::Vector& v, duckdb::idx_t row, py::handle o) {
        if (o.is_none()) {
            write_null(v, row);
            return;
        }
        switch (v.GetType().id()) {
            case duckdb::LogicalTypeId::VARCHAR: {
                std::string s = py::str(py::reinterpret_borrow<py::object>(o)).cast<std::string>();
                out_data<duckdb::string_t>(v)[row] = duckdb::StringVector::AddString(v, s.data(), s.size());
                break;
            }
            case duckdb::LogicalTypeId::BIGINT:
            case duckdb::LogicalTypeId::INTEGER:
                write_number(v, row, o.cast<int64_t>());
                break;
            case duckdb::LogicalTypeId::DOUBLE:
            case duckdb::LogicalTypeId::FLOAT:
                write_number(v, row, py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>());
                break;
            case duckdb::LogicalTypeId::BOOLEAN:
                write_number(v, row, o.cast<bool>());
                break;
            case duckdb::LogicalTypeId::LIST: {
                py::list items = py::list(py::reinterpret_borrow<py::object>(o));
                const duckdb::idx_t offset = duckdb::ListVector::GetListSize(v);
                const duckdb::idx_t n = items.size();
                duckdb::ListVector::Reserve(v, offset + n);
                auto& child = list_child(v);
                for (duckdb::idx_t i = 0; i < n; i++) write_py(child, offset + i, items[i]);
                duckdb::ListVector::SetListSize(v, offset + n);
                out_data<duckdb::list_entry_t>(v)[row] = duckdb::list_entry_t(offset, n);
                break;
            }
            case duckdb::LogicalTypeId::STRUCT: {
                const duckdb::idx_t nchild = struct_child_count(v);
                if (py::isinstance<py::dict>(o)) {
                    py::dict d = py::reinterpret_borrow<py::dict>(o);
                    for (duckdb::idx_t i = 0; i < nchild; i++) {
                        py::str key(struct_child_name(v.GetType(), i));
                        write_py(struct_child(v, i), row, d.contains(key) ? py::object(d[key]) : py::object(py::none()));
                    }
                } else {
                    py::tuple t = py::tuple(py::reinterpret_borrow<py::object>(o));
                    for (duckdb::idx_t i = 0; i < nchild; i++)
                        write_py(struct_child(v, i), row, i < t.size() ? py::object(t[i]) : py::object(py::none()));
                }
                break;
            }
            default:
                throw std::runtime_error("hipy_duck::write_py: unsupported result type " + v.GetType().ToString());
        }
    }

}  // namespace hipy_duck
