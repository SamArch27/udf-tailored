# Shape specialization (hipy.speculative.compile_shaped, hipy/lib/shaped.py): the UDFBench date
# UDFs compiled for r"\d{4}-\d{2}-\d{2}". Rows of that shape take the folded fast path, every other
# row the generic compiled path; both must answer exactly as CPython does.
import pytest

import hipy.lib.shaped as shaped
from hipy.speculative import compile_shaped
from hipy.test_utils import observe_typed_fn

DATE = r"\d{4}-\d{2}-\d{2}"
INPUTS = ["2020-06-15", "1999-12-01", "0000-00-00", "2020-6-15", "2020/06/15", "20200615", "", "2020-06-1x",
          "2020-06-15 ", "x", "-", "2020--15", "２０２０-06-15", "2020-06-15T00", "2020-06- 5", "2020-06-+5",
          "2020-06-1_5", "2020-06-1__5", "2020-06-_15", "2020-06-99999999999999999999", "2020-06-\t7 "]   # (no newline: the harness reads one line per row)


def extractday(arg: str) -> int:
    if arg:
        try:
            return int(arg[arg.rfind('-') + 1:])
        except:
            return -1
    else:
        return None


def extractmonth(arg: str) -> int:
    if arg:
        try:
            return int(arg[arg.find('-') + 1:arg.rfind('-')])
        except:
            return -1
    else:
        return None


def extractyear(arg: str) -> int:
    if arg:
        try:
            return int(arg[:arg.find('-')])
        except:
            return -1
    else:
        return None


def cleandate(pubdate: str) -> str:
    if pubdate:
        try:
            if "-" in pubdate:
                splitnum = pubdate.count('-')
                pubdate_split = pubdate.split("-")
                if splitnum == 1:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + "01"
                elif splitnum == 2:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + pubdate_split[2]
                else:
                    return None
            elif "/" in pubdate:
                splitnum = pubdate.count('/')
                pubdate_split = pubdate.split("/")
                if splitnum == 1:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + "01"
                elif splitnum == 2:
                    return pubdate_split[0] + "-" + pubdate_split[1] + "-" + pubdate_split[2]
                else:
                    return None
            else:
                return None
        except:
            return None
    else:
        return None


def test_parse_shape():
    assert len(shaped.parse_shape(DATE)) == 10
    assert shaped.parse_shape(r"[A-C]{2}x")[0] == frozenset(b"ABC")
    for bad in (r"\d+", r"\d{2,4}", r"a|b", r"\w{3}", "é{2}", r"(ab)"):
        with pytest.raises(shaped.ShapeError):
            shaped.parse_shape(bad)


# The rows CPython answers: none of the shape's own rows ever; of the others, only those the
# generic path cannot answer exactly (find/rfind are compiled for ASCII text only).
CPYTHON_ROWS = {extractday: {"２０２０-06-15", "2020-06-99999999999999999999"},   # (and a value beyond 64 bits)
                extractmonth: {"２０２０-06-15"}, extractyear: {"２０２０-06-15"},
                cleandate: set()}


@pytest.mark.parametrize("udf", [extractday, extractmonth, extractyear, cleandate])
def test_date_udfs(udf):
    got = observe_typed_fn(compile_shaped(udf, {list(udf.__code__.co_varnames)[0]: DATE}), [(x,) for x in INPUTS])
    want = []
    for x in INPUTS:
        if x in CPYTHON_ROWS[udf]:
            want.append("<fallback>")
            continue
        try:
            r = udf(x)
            want.append("<null>" if r is None else str(r))
        except Exception:
            want.append("<raised>")
    assert got == want, "\n".join(f"{x!r}: got {g!r}, want {w!r}" for x, g, w in zip(INPUTS, got, want) if g != w)


# Several shapes for one argument: each is its own guarded fast path, tried in order (views_stats
# writes its dates as YYYY/MM, artifacts as YYYY-MM-DD).
def test_cleandate_two_shapes():
    inputs = ["2020-06-15", "2018/04", "2018/4", "2018/04/01", "", "x"]
    got = observe_typed_fn(compile_shaped(cleandate, {"pubdate": [DATE, r"\d{4}/\d{2}"]}), [(x,) for x in inputs])
    want = []
    for x in inputs:
        r = cleandate(x)
        want.append("<null>" if r is None else str(r))
    assert got == want


# The guards alone (fold=False, the paper's progressive measurement): the fast path gets the plain
# string, so every answer is the generic code's -- still Python's.
@pytest.mark.parametrize("udf", [extractday, cleandate])
def test_guards_without_folding(udf):
    inputs = ["2020-06-15", "1999-12-01", "2020-6-15", "2020/06/15", "", "x", "2020-06-1x"]
    got = observe_typed_fn(compile_shaped(udf, {list(udf.__code__.co_varnames)[0]: DATE}, fold=False), [(x,) for x in inputs])
    want = []
    for x in inputs:
        try:
            r = udf(x)
            want.append("<null>" if r is None else str(r))
        except Exception:
            want.append("<raised>")
    assert got == want, list(zip(inputs, got, want))
