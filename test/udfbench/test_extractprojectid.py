import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.intrinsics
import hipy.intrinsics as intrinsics
# NOTE: without_except omitted: the compiled body calls intrinsics.call_builtin(...) directly (needed since this bypasses the re module entirely -- see builtin::string::find_isolated_digit_run), which -- unlike a real str/re method -- has no meaning when replayed as plain Python (no _context available outside tracing), so it can't safely double as the runtime fallback's source the way the other UDFs' no_except bodies do.
@hipy.compiled_function
def extractprojectid(input:str):

    if input:
        try:
            return intrinsics.call_builtin("scalar.string.find_isolated_digit_run", str, [input, 6])
        except: return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractprojectid('abc 123456 def'))
    print(extractprojectid(not_constant('abc 123456 def')))


def test_extractprojectid_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
123456
123456
""", debug=False)
