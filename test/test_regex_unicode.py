# Regexes match Python's str semantics on text beyond ASCII: \w, \d and . see characters, not
# bytes (PCRE2_UTF | PCRE2_UCP), and an empty match steps over a whole character.
# Expected output is computed by running the same functions in CPython.
import re

import hipy
import hipy.interpreter
import hipy.lib.re
from hipy.test_utils import not_constant

TEXTS = [
    "Él está en São Paulo",
    "3π ≈ 9.42, √s=7 TeV",
    "日本語 テキスト 123",
    "ünïcödé_wörd x",
    "plain ascii",
]


def words(text: str) -> str:
    return "|".join(re.compile(r"\w+").findall(text))


def tokens(text: str) -> str:
    # keywords' pattern (UDFBench U21)
    return " ".join(x for x in re.compile(r"([\d.]+\b|\w+)", re.UNICODE).findall(text) if x != ".")


def chars(text: str) -> str:
    return "|".join(re.compile(r".").findall(text))


def empties(text: str) -> str:
    return str(len(re.compile(r"x*").findall(text)))


def vowels_gone(text: str) -> str:
    return re.compile(r"([aeiouyé])").sub(r"<\1>", text)


@hipy.compiled_function
def fn_unicode():
    for t in ["Él está en São Paulo", "3π ≈ 9.42, √s=7 TeV", "日本語 テキスト 123", "ünïcödé_wörd x", "plain ascii"]:
        t = not_constant(t)
        print(words(t))
        print(tokens(t))
        print(chars(t))
        print(empties(t))
        print(vowels_gone(t))


PY = [words, tokens, chars, empties, vowels_gone]     # the plain Python functions, for expected
for _f in PY:
    globals()[_f.__name__] = hipy.compiled_function(_f)


def test_regex_unicode():
    expected = [f(t) for t in TEXTS for f in PY]
    hipy.interpreter.check_prints(fn_unicode, "\n" + "\n".join(expected) + "\n", debug=False)
