import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


# NOTE: except is unreachable for str-typed input: split/join/set membership on strings can't fail here. Still worth compiling and running, since it's the only UDF that exercises the new `set` type end to end.
_stopwords = set(['the', 'a', 'an', 'on', 'in', 'of', 'to', 'and', 'is', 'at', 'it'])

@hipy.compiled_function
def filterstopwords(words:str):

    if words:
        try:
            return ' '.join([k for k in words.split(' ') if k!='' and k[0].lower()+k[1:] not in _stopwords])
        except:
            return ''
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(filterstopwords('the cat sat on a mat'))
    print(filterstopwords(not_constant('the cat sat on a mat')))


def test_filterstopwords_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
cat sat mat
cat sat mat
""", debug=False)
