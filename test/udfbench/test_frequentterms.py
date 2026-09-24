import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.collections
import hipy.lib.heapq
from collections import Counter
import heapq


# NOTE: except is unreachable: split/Counter/nlargest/join on well-typed
# (str, int) input can't fail here.
@hipy.compiled_function
def frequentterms(input:str,N:int)->str:
    if input:
        try:
            words_list = input.split()
            word_counts = Counter(word.lower() for word in words_list)
            frequent_terms = heapq.nlargest(N, word_counts, key=word_counts.get)
            return ' '.join([word for word in frequent_terms])
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(frequentterms('a b a c a b a', 1))
    print(frequentterms(not_constant('a b a c a b a'), not_constant(1)))
    print(frequentterms('apple apple apple banana banana cherry', 2))
    print(frequentterms(not_constant('apple apple apple banana banana cherry'), not_constant(2)))


def test_frequentterms_with_except():
    # Ground truth obtained by running the original, unmodified
    # frequentterms.py directly in plain Python. Second input deliberately
    # has no ties in count (apple=3, banana=2, cherry=1) -- with a tie,
    # which of the tied words comes back depends on tie-breaking order,
    # and heapq.nlargest's own narrow stand-in (hipy/lib/heapq.py)
    # doesn't match real heapq's tie-breaking, by design/documented there.
    hipy.interpreter.check_prints(fn_with_except, """
a
a
apple banana
apple banana
""", debug=False)
