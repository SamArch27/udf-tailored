# itertools.combinations (hipy/lib/itertools.py): a builtin for lists of strings, streamed into
# a loop that only reads each combination (hipy/opt/stream_producers.py), Python-level otherwise.
import itertools
import json

import hipy
import hipy.lib.itertools  # noqa: F401
import hipy.lib.json  # noqa: F401
from hipy.test_utils import check_typed


def pairs_json(doc: str, n: int) -> str:
    names = json.loads(doc)
    out = []
    for c in itertools.combinations(names, n):
        out.append(json.dumps([x for x in c]))
    return " ".join(out)


def kept(doc: str) -> str:
    # the combinations escape the loop (kept in a list): no reused buffer, each its own list
    names = json.loads(doc)
    out = []
    for c in itertools.combinations(names, 2):
        out.append(c)
    flat = []
    for c in out:
        for x in c:
            flat.append(x)
    return json.dumps(flat)


DOCS = ['["a","b","c","d"]', '["x"]', '[]', '["a","b"]', '["é","ü","ß","日本"]',
        # (escaped once per name, before the loop: stream_producers.hoist_json_escapes)
        '["q\\"uote","back\\\\slash","tab\\tnl\\n","\\u0001ctl","emoji \\ud83d\\ude00","a long name of many bytes"]']
COMPILED = False    # (every case: the compiled code answers exactly as CPython; json.loads is
                    # compiled for its predicted type, list[str], see hipy/lib/json.py)


def test_pairs():
    check_typed(pairs_json, "list[str]", [((d, n), COMPILED) for d in DOCS for n in [0, 1, 2, 3, 5]])


def test_kept():
    check_typed(kept, "list[str]", [((d,), COMPILED) for d in DOCS])


def first_last(doc: str) -> str:
    # the combinations are kept and read after the loop: each must be its own list
    names = json.loads(doc)
    keep = []
    for c in itertools.combinations(names, 2):
        keep.append(c)
    if len(keep) == 0:
        return "-"
    return json.dumps([x for x in keep[0]]) + json.dumps([x for x in keep[len(keep) - 1]])


def test_first_last():
    check_typed(first_last, "list[str]", [((d,), COMPILED) for d in DOCS])
