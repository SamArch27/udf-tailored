# ---------------------------------------------------------------------
# Loops over s.split(...)/re.findall(...) that never build the list (hipy/opt/stream_producers.py),
# and the string peepholes of hipy/opt/peepholes.py: each test runs the same function as
# plain Python and compiled and compares what they print.
# ---------------------------------------------------------------------
import contextlib
import io
import json
import re

import hipy
import hipy.interpreter
import hipy.lib.json
import hipy.lib.re
from hipy.test_utils import not_constant, same_as_python_annotated


def _same_as_python(fn):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn.pyfunc()
    hipy.interpreter.check_prints(fn, out.getvalue(), debug=False)


@hipy.compiled_function
def fn_split_loops():
    s = not_constant("the cat  sat on the mat")
    # filtered comprehension, joined (the piece is only read, then copied into the list)
    print(" ".join([w for w in s.split(" ") if len(w) > 2]))
    # into a set, lowered, counted
    seen = set([w for w in s.split(" ")])
    print(len(seen), "the" in seen, "" in seen)
    print([w.lower() for w in not_constant("A b C").split(" ")])
    # break stops the split; the element survives the loop
    last = ""
    for w in s.split(" "):
        if w == "sat":
            break
        last = w
    print(last)
    # maxsplit
    print([w for w in s.split(" ", 2)], [w for w in s.split(" ", 0)])
    print([w for w in not_constant("  a b   c  ").split()], [w for w in not_constant(" a b c ").split(None, 1)])
    print([w for w in not_constant("").split(" ")], [w for w in not_constant("").split()])
    # json.dumps of the pieces (escaped straight into the result)
    print(json.dumps([w for w in not_constant('a "b" c\\d é').split(" ")]))
    try:
        for w in s.split(not_constant("")):
            print("never", w)
    except:
        print("empty separator")


def test_split_loops():
    same_as_python_annotated(fn_split_loops)       # (json.dumps compiles only annotated)


@hipy.compiled_function
def fn_findall_loops():
    p = re.compile(r"(\d+)")
    s = not_constant("a1 b22 c333 d4444")
    print([m for m in p.findall(s) if len(m) > 1])
    total = 0
    for m in p.findall(s):
        if m == "333":
            break
        total += int(m)
    print(total)
    print([m for m in re.compile(r"x*").findall(not_constant("axxb"))])


def test_findall_loops():
    _same_as_python(fn_findall_loops)


@hipy.compiled_function
def fn_nth():
    s = not_constant("a::b::c")
    print(s.split("::")[0], s.split("::")[2], s.split("::", 1)[1])
    print(not_constant("  x  y ").split()[1])
    try:
        print(s.split("::")[3])
    except:
        print("index error")
    print(re.findall(r"(?<!\d)[0-9]{6}(?!\d)", not_constant("x 123456 654321"))[0])
    try:
        print(re.findall(r"(?<!\d)[0-9]{6}(?!\d)", not_constant("1234567"))[0])
    except:
        print("no match")


def test_nth():
    _same_as_python(fn_nth)


@hipy.compiled_function
def fn_char_compare():
    for s in [not_constant('["a"]'), not_constant("x"), not_constant("'"), not_constant("\\")]:
        print(s[0] == '[', s[0] != 'x', s[0] == "'", s[0] == "\\")
    try:
        print(not_constant("")[0] == '[')
    except:
        print("index error")


def test_char_compare():
    _same_as_python(fn_char_compare)


@hipy.compiled_function
def fn_join_lists():
    s = not_constant('pear apple fig  "quoted" ta\tb back\\slash')
    words = s.split(" ")
    # sep.join / json.dumps of a materialized list[str]: peepholes' scalar.string.join_list
    print(" ".join(sorted(words)))
    print(json.dumps(sorted(words)))
    sep = not_constant("--")
    print(sep.join(words))
    empty = s.split(" ")[0:0]
    print("[" + ",".join(empty) + "]")
    print(json.dumps(empty))
    one = s.split(" ")[0:1]
    print(", ".join(one))
    print(json.dumps([w.upper() for w in words]))


def test_join_lists():
    same_as_python_annotated(fn_join_lists)


@hipy.compiled_function
def fn_split_views():
    # splits whose pieces are only read: lists of std::string_view (hipy/opt/list_views.py)
    s = not_constant("pear apple  fig banana apple")
    print(" ".join(sorted(s.split(" "))))
    parts = s.split()
    print(len(parts))
    print(parts[1])
    n = 0
    for p in s.split(" "):
        if p.startswith("a"):
            n = n + len(p)
    print(n)
    t = s.split(" ")
    t.append("zz")      # (appended to: stays a list of strings)
    print(" ".join(t))


def test_split_views():
    _same_as_python(fn_split_views)
