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
    """For testing the "no except anywhere -> runtime falls back to the
    interpreter" path: `fn` is expected to fail when compiled and run,
    because the UDF it calls has no except and nothing else catches the
    resulting error. HiPy's runtime fallback should then re-run fn's own
    (uncompiled) source in the embedded interpreter -- which calls that
    same no-except UDF -- and since that's genuine, unmodified Python,
    it's *supposed* to raise, exactly like calling it directly would.

    `reference_call` is a zero-arg callable that reproduces that same call
    in plain Python right here, so the expected exception type is derived
    from actually running the code rather than guessed/hardcoded. A
    passing test proves: the compiled path didn't silently return wrong
    output, and the process's failure carries evidence of the same
    exception type real Python raises for this input -- i.e. the fallback
    genuinely executed real Python and got a real answer, wrong as it may
    look at first (an exception IS the correct answer here).
    """
    try:
        reference_call()
    except Exception as e:
        expected_exc_name = type(e).__name__
    else:
        raise AssertionError(
            "reference_call() did not raise -- this test's failure-triggering "
            "input doesn't actually fail in plain Python, so it can't check "
            "the fallback path. Fix the input, not this helper.")

    if debug is None:
        if "HIPY_DEBUG" in os.environ:
            debug = bool(os.environ["HIPY_DEBUG"])
        else:
            debug = True
    module = compiler.compile(fn, fallback=False, debug=debug)
    cout, cerr, rc = cppbackend.run(fn.get_name(), module)
    assert rc != 0, (
        f"expected the compiled program to fail (propagating {expected_exc_name} "
        f"via the interpreter fallback, since there's no enclosing try/except "
        f"anywhere), but it exited cleanly (rc=0) with stdout:\n{cout}")
    assert expected_exc_name in cerr, (
        f"the program did fail (rc={rc}), but stderr doesn't mention "
        f"{expected_exc_name} -- can't confirm this was the right kind of "
        f"failure (the real UDF exception via the interpreter fallback) "
        f"rather than something else going wrong. stderr:\n{cerr}")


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
