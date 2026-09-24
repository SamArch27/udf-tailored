import subprocess
import os
import hipy.ir as ir
import hipy.compiler as compiler
#import dbpy.passes
#import dbpy.translator
import pathlib
import json
import sys

from hipy import cppbackend

if "DBPY_BACKEND" in os.environ and os.environ["DBPY_BACKEND"].lower() == "lingodb":
    from dbpy import lingodbbackend


def run_interpreter(function_name, module: ir.Module):
    if module is None:
        return "", "module was none", -100
    as_json = json.dumps(module.serialize())
    json_file = f"{pathlib.Path(__file__).parent.resolve()}/../program.dbpyir.json"
    with open(json_file, "w") as program_file:
        program_file.write(as_json)
    binary = f"{pathlib.Path(__file__).parent.resolve()}/../../interpreter/cmake-build-debug/interpreter"
    if "DBPYIR_INTERPRETER" in os.environ:
        binary = os.environ["DBPYIR_INTERPRETER"]
    command = [binary, function_name, json_file]

    try:
        print(':'.join(sys.path))
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   env={"PYTHONPATH": ':'.join(sys.path)})
        stdout, stderr = process.communicate()
        return stdout.decode('utf-8'), stderr.decode('utf-8'), process.returncode
    except Exception as e:
        return None, str(e), -1


def show(result):
    stdout, stderr, returncode = result
    if returncode != 0:
        print(f"Error running interpreter (exited with {returncode}):", file=sys.stderr)
        print(stderr, file=sys.stderr)
        print(stdout)
        return
    print(stdout)
    print(stderr, file=sys.stderr)


def check_raises_like_python(fn, reference_call, debug=False):
    """For testing a UDF with no try/except anywhere: `fn` is expected to
    fail when compiled and run, because the error it hits has nothing
    catching it. HiPy raises a plain C++ exception (builtin::HipyError,
    or occasionally a lower-level std:: one) for this; nothing catches it
    at the top either, so it propagates out of main() uncaught and
    terminates the process -- there's no re-execution in a real Python
    interpreter to compare exception types/messages against, so this
    only checks that the compiled program actually fails (rather than
    silently returning wrong output).

    `reference_call` is a zero-arg callable that reproduces the same call
    in plain Python right here, so the test's premise -- that this input
    genuinely fails -- is verified rather than assumed: a passing test
    proves both that plain Python does raise for this input, and that
    the compiled program fails too instead of returning a bogus result.
    """
    try:
        reference_call()
    except Exception:
        pass
    else:
        raise AssertionError(
            "reference_call() did not raise -- this test's failure-triggering "
            "input doesn't actually fail in plain Python, so it can't check "
            "this path. Fix the input, not this helper.")

    if debug is None:
        if "HIPY_DEBUG" in os.environ:
            debug = bool(os.environ["HIPY_DEBUG"])
        else:
            debug = True
    module = compiler.compile(fn, fallback=False, debug=debug)
    cout, cerr, rc = cppbackend.run(fn.get_name(), module)
    assert rc != 0, (
        f"expected the compiled program to fail (an unrecovered error, with "
        f"no enclosing try/except anywhere, should propagate out of main() "
        f"uncaught and terminate the process), but it exited cleanly (rc=0) "
        f"with stdout:\n{cout}")


def check_prints(fn, str,fallback=False, debug=None):
    if debug is None:
        if "HIPY_DEBUG" in os.environ:
            debug = bool(os.environ["HIPY_DEBUG"])
        else:
            debug = True
    module = compiler.compile(fn,fallback=fallback,debug=debug)#, forward_error=True,fallback___topython__=fallback)
    cout, cerr, rc = cppbackend.run(fn.get_name(), module)
    if rc != 0:
        print(f"Error running cpp standalone (exited with {rc}):", file=sys.stderr)
        print(cerr, file=sys.stderr)
        print(cout, file=sys.stderr)
        assert False
    if len(cerr) > 0:
        print(cerr, file=sys.stderr)
        assert False
    if cout.strip() != str.strip():
        print(f"Expected:\n{str}\nGot:\n{cout}", file=sys.stderr)
        assert False
