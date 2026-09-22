#ifndef BUILTIN_UNICODE_H
#define BUILTIN_UNICODE_H

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unicode/ucasemap.h>
#include <unicode/ustring.h>

namespace builtin::string {
inline std::string lower_unicode(const std::string &s) {
    if (s.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("lower_unicode: input exceeds ICU's length limit");
    }
    const auto length = static_cast<int32_t>(s.size());

    // Reject malformed UTF-8 instead of silently replacing invalid bytes.
    // Preflight validates without allocating a UTF-16 copy.
    UErrorCode status = U_ZERO_ERROR;
    int32_t utf16_length = 0;
    u_strFromUTF8(nullptr, 0, &utf16_length, s.data(), length, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw std::invalid_argument("lower_unicode: invalid UTF-8");
    }

    // Reuse a root-locale case mapper per thread; never use mutable global
    // locale state. The empty locale string selects root explicitly.
    static thread_local const auto mapper = [] {
        UErrorCode error = U_ZERO_ERROR;
        std::unique_ptr<UCaseMap, decltype(&ucasemap_close)> result(
            ucasemap_open("", 0, &error), &ucasemap_close);
        if (U_FAILURE(error)) {
            throw std::runtime_error(std::string("lower_unicode: ") + u_errorName(error));
        }
        return result;
    }();

    status = U_ZERO_ERROR;
    const int32_t required = ucasemap_utf8ToLower(
        mapper.get(), nullptr, 0, s.data(), length, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw std::runtime_error(std::string("lower_unicode: ") + u_errorName(status));
    }
    if (required < 0) {
        throw std::length_error("lower_unicode: output exceeds ICU's length limit");
    }
    if (required == 0) return {};

    // Explicit lengths preserve embedded NULs. ICU may return a harmless
    // U_STRING_NOT_TERMINATED_WARNING for this exact-sized destination;
    // std::string itself supplies the terminating NUL outside its size.
    std::string result(static_cast<size_t>(required), '\0');
    status = U_ZERO_ERROR;
    const int32_t written = ucasemap_utf8ToLower(
        mapper.get(), result.data(), required, s.data(), length, &status);
    if (U_FAILURE(status)) {
        throw std::runtime_error(std::string("lower_unicode: ") + u_errorName(status));
    }
    result.resize(static_cast<size_t>(written));
    return result;
}

} // namespace builtin::string

#endif // BUILTIN_UNICODE_H
