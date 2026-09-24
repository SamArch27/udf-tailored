#ifndef BUILTIN_COMMONS_H
#define BUILTIN_COMMONS_H
#include<memory>
#include<vector>
#include <cstdint>
#include <string>
#include <stdexcept>
namespace builtin {
    // ---------------------------------------------------------------------
    // All HiPy-internal failure paths (index errors, parse errors, etc.)
    // signal failure by throwing this directly -- an ordinary C++
    // exception, not a sticky error code. It's caught only where Python
    // source has an explicit try/except (the try_except/try_or_default
    // builtins generate a real try/catch for that); an unrecovered error
    // propagates as a normal uncaught exception all the way out of the
    // generated main(), terminating the process, exactly like an
    // unhandled exception would in plain Python.
    // ---------------------------------------------------------------------
    class HipyError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    // ---------------------------------------------------------------------
    // Sticky "null" flag: set whenever a value that was conceptually
    // Python's `None` (e.g. a `return None` guard/sentinel branch such as
    // `attempt = helper(...); if attempt: ...`) gets merged with a real,
    // concretely-typed branch. HiPy has no Optional/nullable type, so
    // instead of carrying `None` itself, the compiler substitutes a
    // default-constructed value of whatever type the other branch has
    // (see hipy/value.py's VoidValue.__merge__) and records that the
    // substitution happened here. This is observational only -- nothing
    // currently branches on it automatically -- callers that care can
    // check hipy_is_null()/hipy_take_null() after a call that might have
    // taken this path.
    //
    // thread_local so it is safe if multiple UDF invocations ever run
    // concurrently on different threads.
    // ---------------------------------------------------------------------
    inline thread_local bool hipy_null_flag = false;

    inline void hipy_set_null() {
        hipy_null_flag = true;
    }

    inline bool hipy_is_null() {
        return hipy_null_flag;
    }

    inline bool hipy_take_null() {
        bool was_null = hipy_null_flag;
        hipy_null_flag = false;
        return was_null;
    }

    inline void hipy_clear_null() {
        hipy_null_flag = false;
    }

}
namespace builtin {
    template<class ElT>
    using List=std::shared_ptr<std::vector<ElT>>;
    template<typename FuncT, typename ClosureT>
    class bound_fn {
    public:
        bound_fn(FuncT func, ClosureT closure) : func_(func), closure_(closure) {
        }

        template<typename... Args>
        auto operator()(Args&&... args) const {
            return call(std::index_sequence_for<Args...>(), std::forward<Args>(args)...);
        }

    private:
        template<std::size_t... Is, typename... Args>
        auto call(std::index_sequence<Is...>, Args&&... args) const {
            return func_(std::forward<Args>(args)..., closure_);
        }

        FuncT func_;
        ClosureT closure_;
    };
}
#endif //BUILTIN_COMMONS_H
