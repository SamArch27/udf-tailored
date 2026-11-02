# ---------------------------------------------------------------------
# Places where compiled code used to compute something other than CPython, found by the
# differential harness (test/differential) and fixed. Each test runs the same function twice --
# as plain Python and compiled -- and compares what they print.
# ---------------------------------------------------------------------
import contextlib
import io
import json

import hipy
import hipy.interpreter
import hipy.lib.json
from hipy.test_utils import not_constant, same_as_python_annotated


def _same_as_python(fn):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn.pyfunc()
    hipy.interpreter.check_prints(fn, out.getvalue(), debug=False)


# Slice bounds are clamped, never an error; negative bounds count from the end.
@hipy.compiled_function
def fn_slices():
    s = not_constant("abcdef")
    print(s[1:3], s[:2], s[4:], s[-2:], s[3:1], s[1:-1], s[-100:100], s[10:], s[:0], s[2:2])
    short = not_constant("a")
    print(short[1:3], short[-5:], short[5:9], short[:-3])
    l = [not_constant("p"), "q", "r", "s"]
    print(l[1:3], l[:2], l[-2:], l[3:1], l[1:-1], l[-100:100], l[10:], l[::2])


def test_slices():
    _same_as_python(fn_slices)


# // floors and % takes the divisor's sign.
@hipy.compiled_function
def fn_int_division():
    a = not_constant(7)
    b = not_constant(2)
    na = 0 - a
    nb = 0 - b
    print(a // b, a % b, na // b, na % b, a // nb, a % nb, na // nb, na % nb)
    print(not_constant(-6) // 3, not_constant(-6) % 3, not_constant(0) // 5, not_constant(0) % -5)


def test_int_division():
    _same_as_python(fn_int_division)


# Division by zero raises (and can be caught), for / // and %.
@hipy.compiled_function
def div(a: int, b: int) -> str:
    try:
        return str(a / b)
    except:
        return "ZeroDivisionError"


@hipy.compiled_function
def floordiv_mod(a: int, b: int) -> int:
    try:
        return a // b + a % b
    except:
        return -1


@hipy.compiled_function
def fn_zero_division():
    print(div(not_constant(1), not_constant(0)), div(not_constant(1), not_constant(4)))
    print(floordiv_mod(not_constant(7), not_constant(0)), floordiv_mod(not_constant(7), not_constant(2)))


def test_zero_division():
    _same_as_python(fn_zero_division)


# `for x in xs: return x` (the loop variable is not bound before the loop).
@hipy.compiled_function
def first(xs: str) -> str:
    for x in xs.split(","):
        return x
    return "none"


@hipy.compiled_function
def fn_return_loop_variable():
    print(first(not_constant("a,b")), first(not_constant("")))


def test_return_loop_variable():
    _same_as_python(fn_return_loop_variable)


# json.dumps escapes everything outside printable ASCII (its default, ensure_ascii=True).
@hipy.compiled_function
def fn_json_dumps():
    print(json.dumps([not_constant("café \U0001f600"), "\x7f\x01\"\\\n", " ￿", "plain"]))


def test_json_dumps():
    same_as_python_annotated(fn_json_dumps)        # (json.dumps compiles only annotated)


# String literals keep their bytes: non-ASCII and control characters.
@hipy.compiled_function
def fn_string_literals():
    s = not_constant("éé \U0001f600") + "|café|" + not_constant("tab\tquote\"back\\slash?")
    print(s, s == "éé \U0001f600|café|tab\tquote\"back\\slash?", "é" in s, "#".join(s.split(" ")))


def test_string_literals():
    _same_as_python(fn_string_literals)


# What str.split() / strip() treat as whitespace: U+001C..U+001F too.
@hipy.compiled_function
def fn_ascii_whitespace():
    s = not_constant("\x1c a\x1db \x1e\tc\x1f\n")
    # (joined rather than printed as lists: HiPy's repr of a str does not escape control characters)
    print("|".join(s.split()) + "<" + s.strip() + "><" + s.rstrip() + "><" + not_constant(" \x0b\x0cx\r\n ").strip() + ">")


def test_ascii_whitespace():
    _same_as_python(fn_ascii_whitespace)


# count of an empty pattern is per character.
@hipy.compiled_function
def fn_count_empty():
    print(not_constant("abc").count(""), not_constant("").count(""), not_constant("aXa").count("a"))


def test_count_empty():
    _same_as_python(fn_count_empty)


# A return nested in an if that does not always return: what follows the outer if still runs.
@hipy.compiled_function
def pick(a: int, b: int) -> str:
    if a > 0:
        if b > 0:
            return "both"
    return "rest"


@hipy.compiled_function
def pick_more(a: int, b: int) -> str:
    x = "x"
    if a > 0:
        x = x + "a"
        if b > 0:
            return x + "b"
        x = x + "!"
    else:
        if b > 5:
            return "else-b"
    x = x + "?"
    if b < 0:
        return x + "neg"
    return x


@hipy.compiled_function
def pick_in_try(a: int) -> str:
    try:
        if a > 0:
            if a > 5:
                return "big"
        elif a < -5:
            return "small"
        return "mid" + str(10 // a)
    except:
        return "zero"


@hipy.compiled_function
def fn_nested_returns():
    print(pick(not_constant(1), not_constant(1)), pick(not_constant(1), not_constant(0)),
          pick(not_constant(0), not_constant(1)))
    print(pick_more(not_constant(1), not_constant(1)), pick_more(not_constant(1), not_constant(0)),
          pick_more(not_constant(0), not_constant(9)), pick_more(not_constant(0), not_constant(-1)),
          pick_more(not_constant(1), not_constant(-1)), pick_more(not_constant(0), not_constant(1)))
    print(pick_in_try(not_constant(9)), pick_in_try(not_constant(2)), pick_in_try(not_constant(-9)),
          pick_in_try(not_constant(-2)), pick_in_try(not_constant(0)))


def test_nested_returns():
    _same_as_python(fn_nested_returns)


# Slices with a step, of either sign.
@hipy.compiled_function
def fn_stepped_slices():
    s = not_constant("abcdefg")
    k = len(not_constant("ab"))
    print(s[::-1], s[::2], s[1::2], s[5:1:-2], s[::-2], s[-1:0:-1], s[::k], s[::-k], s[10::-3], s[:-10:-1] + "|")
    l = [not_constant("p"), "q", "r", "s", "t"]
    print(l[::-1], l[3:0:-2], l[::k], l[-2::-1], l[1:4:2])
    try:
        print(s[::len(not_constant(""))])
    except:
        print("ValueError")


def test_stepped_slices():
    _same_as_python(fn_stepped_slices)


# str.replace does not look at what it inserted; an empty pattern matches between characters.
# str.split with an empty separator is an error.
@hipy.compiled_function
def fn_replace_split():
    s = not_constant("banana")
    print(s.replace("a", "aa"), s.replace("an", "nan"), s.replace("", "-"), s.replace("x", "y"), s.replace("a", ""),
          not_constant("").replace("", "-"), not_constant("é!").replace("", "."))
    try:
        print(len(s.split(not_constant(""))))
    except:
        print("ValueError")


def test_replace_split():
    _same_as_python(fn_replace_split)


# ord / chr work on code points; repr escapes; isdigit looks at every character.
@hipy.compiled_function
def one_ord(s: str) -> str:
    try:
        return str(ord(s))
    except:
        return "TypeError"


@hipy.compiled_function
def one_chr(n: int) -> str:
    try:
        return chr(n)
    except:
        return "ValueError"


@hipy.compiled_function
def fn_ord_chr_repr():
    print(one_ord(not_constant("a")), one_ord(not_constant("é")), one_ord(not_constant("\U0001f600")),
          one_ord(not_constant("")), one_ord(not_constant("ab")))
    print(one_chr(not_constant(97)), one_chr(not_constant(233)), one_chr(not_constant(128512)),
          one_chr(not_constant(-1)), one_chr(not_constant(1114112)))
    print(repr(not_constant("plain")), repr(not_constant("it's")), repr(not_constant('say "hi"')),
          repr(not_constant("both ' and \"")), repr(not_constant("tab\tnl\nback\\x\x01\x7f")))
    print([not_constant("it's"), "b\n"], (not_constant("a'b"), 1))
    print(not_constant("123").isdigit(), not_constant("12a").isdigit(), not_constant("").isdigit(),
          not_constant("7").isdigit())


def test_ord_chr_repr():
    _same_as_python(fn_ord_chr_repr)


# Unary minus; int() of a float that is not a number.
@hipy.compiled_function
def to_int(x: float) -> str:
    try:
        return str(int(x))
    except:
        return "error"


@hipy.compiled_function
def fn_unary_minus_and_int():
    a = not_constant(7)
    x = not_constant(2.5)
    print(-a, -x, -(a - 7), to_int(x), to_int(-x), to_int(x * 1e308 * 1e308), to_int(not_constant(1e18)))


def test_unary_minus_and_int():
    _same_as_python(fn_unary_minus_and_int)


# `x op= y` is `x = x op y` for types without an in-place form (str, list).
@hipy.compiled_function
def fn_augmented_assignment():
    s = not_constant("ab")
    s += "cd"
    s += s
    n = not_constant(5)
    n += 2
    n *= 3
    n -= 1
    f = not_constant(1.5)
    f += n
    f /= 4
    l = [not_constant("p")]
    l += ["q", "r"]
    print(s, n, f, l)


def test_augmented_assignment():
    _same_as_python(fn_augmented_assignment)


# After `break`, the loop variable keeps the element the loop stopped at; a loop that returns
# from its body stops there.
@hipy.compiled_function
def stop_at(xs: str, stop: str) -> str:
    x = "none"
    for x in xs.split(","):
        if x == stop:
            break
    return x


@hipy.compiled_function
def first_long(xs: str) -> str:
    for x in xs.split(","):
        if len(x) > 2:
            return x
    return "-"


@hipy.compiled_function
def fn_break_and_return_in_loop():
    print(stop_at(not_constant("a,b,c"), not_constant("b")), stop_at(not_constant("a,b,c"), not_constant("z")),
          stop_at(not_constant(""), not_constant("z")))
    print(first_long(not_constant("ab,abc,abcd")), first_long(not_constant("a,b")))


def test_break_and_return_in_loop():
    _same_as_python(fn_break_and_return_in_loop)


# `and`/`or` evaluate their right operand only when Python does, in every compile (an empty
# word must not be indexed), and give the deciding operand when both have the same type.
@hipy.compiled_function
def fn_short_circuit():
    for k in [not_constant(""), not_constant("ab"), not_constant("xy")]:
        print(k != '' and k[0] == 'a', k == '' or k[0] == 'x', not (k and k[-1] == 'b'))
    words = [w for w in not_constant("cat  sat").split(' ') if w != '' and w[0].lower() + w[1:] != 'sat']
    print(words)
    for name in [not_constant(""), not_constant("bob")]:
        print(name or "nobody", name and name + "!")
    n = not_constant(0)
    print(n or 7, n and n + 1, not_constant(3) and n + 1)


def test_short_circuit():
    _same_as_python(fn_short_circuit)


# A dict iterates in insertion order (re-assigning a key keeps its place), as in Python.
@hipy.compiled_function
def fn_dict_order():
    d = {}
    for w in not_constant("pear fig apple fig kiwi pear").split(' '):
        if w in d:
            d[w] = d[w] + 1
        else:
            d[w] = 1
    print([k for k in d], [k + str(d[k]) for k in d])
    lit = {"z": 1, "a": 2, "m": 3}
    print([k for k in lit])


def test_dict_order():
    _same_as_python(fn_dict_order)
