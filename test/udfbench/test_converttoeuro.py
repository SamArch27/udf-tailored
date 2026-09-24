import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


@hipy.compiled_function
def converttoeuro(x:float,y:str):

    euro_equals = {
        'EUR':1.00,'':1.00,'NOK':11.59,'AUD':1.63,'CAD':1.44,'$':1.09,
        'USD':1.09,'GBP':0.85,'CHF':0.98,'ZAR':20.41,'SGD':1.47,'INR':89.61,
    }
    if x is not None and y is not None:
        try:
            return float(x)/euro_equals[y]
        except:
            return 0.0
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(converttoeuro(10.0, 'USD'))
    print(converttoeuro(10.0, 'XXX'))
    print(converttoeuro(not_constant(10.0), not_constant('USD')))
    print(converttoeuro(not_constant(10.0), not_constant('XXX')))


def test_converttoeuro_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
9.174311926605505
0.0
9.174311926605505
0.0
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def converttoeuro_no_except(x:float,y:str):

    euro_equals = {
        'EUR':1.00,'':1.00,'NOK':11.59,'AUD':1.63,'CAD':1.44,'$':1.09,
        'USD':1.09,'GBP':0.85,'CHF':0.98,'ZAR':20.41,'SGD':1.47,'INR':89.61,
    }
    if x is not None and y is not None:
        return float(x)/euro_equals[y]
    else:
        return None


compiled_converttoeuro_no_except = hipy.compiled_function(converttoeuro_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_converttoeuro_no_except(not_constant(10.0), not_constant('XXX')))


def test_converttoeuro_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: converttoeuro_no_except(10.0, 'XXX'))
