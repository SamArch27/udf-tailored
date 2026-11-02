# hipy/opt/suffix_tries.py: endswith tests of one word against constant suffixes (an unrolled loop
# over a constant tuple, an if/elif chain) answered by one reversed-trie walk -- the compiled
# program must print what Python prints.
import contextlib
import io

import hipy
import hipy.interpreter
from hipy.test_utils import not_constant

SUFFIXES = ('ization', 'ational', 'tional', 'ation', 'ate', 'ness', 'ful', 'li', 'bli', 'ogi', 's',
            'ss', 'ies', 'ied', 'sses', 'é', 'üss', '')


@hipy.compiled_function
def fn_suffixes():
    for w in ["nationalization", "rational", "sensational", "happiness", "carefully", "fully", "bli",
              "logi", "passes", "ss", "s", "", "cries", "cried", "café", "grüss", "üss", "x"]:
        word = not_constant(w)
        hits = []
        for suffix in ('ization', 'ational', 'tional', 'ation', 'ate', 'ness', 'ful', 'li', 'bli', 'ogi', 's',
                       'ss', 'ies', 'ied', 'sses', 'é', 'üss', ''):
            if word.endswith(suffix):
                hits.append(suffix)
        first = "-"
        if word.endswith('sses'):
            first = "sses"
        elif word.endswith('ied') or word.endswith('ies'):
            first = "ie"
        elif word.endswith('us') or word.endswith('ss'):
            first = "us/ss"
        elif word.endswith('s'):
            first = "s"
        print(w, "|".join(hits), first)


def test_suffix_tries():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn_suffixes.pyfunc()
    hipy.interpreter.check_prints(fn_suffixes, out.getvalue(), debug=False)
