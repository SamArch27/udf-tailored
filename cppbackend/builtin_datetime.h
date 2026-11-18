// datetime.date for hipy/lib/datetime.py: a date held as DuckDB's DATE is, its days since
// 1970-01-01 (int32). Included by builtin.h.
#ifndef HIPY_BUILTIN_DATETIME_H
#define HIPY_BUILTIN_DATETIME_H

#include <cstdint>
#include <cstdio>
#include <string>

namespace builtin {

    // (year, month, day) of a day number (days since 1970-01-01), proleptic Gregorian
    // (H. Hinnant's civil_from_days)
    inline void civil_from_days(int64_t z, int64_t &y, unsigned &m, unsigned &d) {
        z += 719468;
        const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
        const unsigned doe = static_cast<unsigned>(z - era * 146097);
        const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        y = static_cast<int64_t>(yoe) + era * 400;
        const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        const unsigned mp = (5 * doy + 2) / 153;
        d = doy - (153 * mp + 2) / 5 + 1;
        m = mp < 10 ? mp + 3 : mp - 9;
        y += (m <= 2);
    }

    // str(date): YYYY-MM-DD
    inline std::string date_isoformat(int32_t days) {
        int64_t y; unsigned m, d;
        civil_from_days(days, y, m, d);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04lld-%02u-%02u", static_cast<long long>(y), m, d);
        return buf;
    }

    // repr(date)'s arguments: "Y, M, D"
    inline std::string date_repr_args(int32_t days) {
        int64_t y; unsigned m, d;
        civil_from_days(days, y, m, d);
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%lld, %u, %u", static_cast<long long>(y), m, d);
        return buf;
    }

#if PY_ENABLED
    // the datetime.date of a day number (date.fromordinal: day 1 is 0001-01-01, 719163 days
    // before 1970-01-01); the GIL is held (the fallback's caller takes it)
    inline py::object date_to_py(int32_t days) {
        // (kept for the process's lifetime: never released, so never touched at exit)
        static PyObject *fromordinal =
            py::object(py::module_::import("datetime").attr("date").attr("fromordinal")).release().ptr();
        return py::reinterpret_borrow<py::function>(fromordinal)(static_cast<int64_t>(days) + 719163);
    }
#endif

}  // namespace builtin

#endif
