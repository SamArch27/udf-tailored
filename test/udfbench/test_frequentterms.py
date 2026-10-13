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
    # ties come back in first-occurrence order, as heapq.nlargest over a Counter gives them
    print(frequentterms(not_constant('b a c b a c d'), not_constant(2)))
    print(frequentterms(not_constant('zeta alpha mid zeta alpha mid omega'), not_constant(2)))
    print(frequentterms(not_constant('x y z'), not_constant(5)))
    print(frequentterms(not_constant('x y z'), not_constant(-1)) == '')


def test_frequentterms_with_except():
    # Ground truth obtained by running the original, unmodified
    # frequentterms.py directly in plain Python.
    hipy.interpreter.check_prints(fn_with_except, """
a
a
apple banana
apple banana
b a
zeta alpha
x y z
True
""", debug=False)
