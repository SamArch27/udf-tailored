import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.collections
import hipy.lib.heapq
import collections
import heapq
# NOTE: except is unreachable: split/Counter/nlargest/join on well-typed (str, int) input can't fail here.
@hipy.compiled_function
def frequentterms(input:str,N:int):

    if input:
        try:
            words_list = input.split()
            lowered = [w.lower() for w in words_list]
            word_counts = collections.Counter(lowered)
            frequent_terms = heapq.nlargest(N, word_counts)
            return ' '.join(frequent_terms)
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(frequentterms('a b a c a b a', 1))
    print(frequentterms(not_constant('a b a c a b a'), not_constant(1)))


def test_frequentterms_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
a
a
""", debug=False)
