import hipy
import hipy.compiler
import hipy.interpreter
import hipy.lib.re
import re
from hipy.test_utils import not_constant

# Porter2 stemming algorithm (stem.py from UDFBench), compiled unmodified
# except for renaming the inner nested `stem` helper to `_stem_word`
# (HiPy's self-recursion detection keys off the function name and doesn't
# account for local shadowing of the outer UDF's own name -- see
# hipy/context.py's current_functions) and adapting three call sites that
# used a real Python re.Match object (r_exp.match(...).start(1),
# ewss_exp1/ewss_exp2.match(...)) to the narrow regex API this compiler
# actually provides (match_group1_start returning an int position, or -1;
# test returning a bool) -- HiPy's re module doesn't build a full Match
# object. Everything else, including all control flow (guard clauses,
# the step_1b/step_2/step_3 for-loops with early returns, the
# exceptional_forms dict and exceptional_early_exit_post_1a frozenset
# lookups, and the step_2_helper/step_3_helper `return None` "no match"
# sentinel pattern) is exactly as written upstream.


@hipy.compiled_function
def stem(input:str)->str:
    
    def porter2(word):
        # Copyright (c) 2008 Michael Dirolf (mike at dirolf dot com)
    
        # Permission is hereby granted, free of charge, to any person
        # obtaining a copy of this software and associated documentation
        # files (the "Software"), to deal in the Software without
        # restriction, including without limitation the rights to use,
        # copy, modify, merge, publish, distribute, sublicense, and/or sell
        # copies of the Software, and to permit persons to whom the
        # Software is furnished to do so, subject to the following
        # conditions:
        
        # The above copyright notice and this permission notice shall be
        # included in all copies or substantial portions of the Software.
        
        # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
        # EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
        # OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
        # NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
        # HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
        # WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
        # FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
        # OTHER DEALINGS IN THE SOFTWARE.
        
        """An implementation of the Porter2 stemming algorithm.
        See http://snowball.tartarus.org/algorithms/english/stemmer.html

        Adapted from pyporter2 by Michael Dirolf.

        This algorithm is more correct but (at least in this implementation)
        several times slower than the original porter algorithm as implemented
        in whoosh.lang.porter.
        """

        
        r_exp = re.compile(r"[^aeiouy]*[aeiouy]+[^aeiouy](\w*)")
        ewss_exp1 = re.compile(r"^[aeiouy][^aeiouy]$")
        ewss_exp2 = re.compile(r".*[^aeiouy][aeiouy][^aeiouywxY]$")
        ccy_exp = re.compile(r"([aeiouy])y")
        s1a_exp = re.compile(r"[aeiouy].")
        s1b_exp = re.compile(r"[aeiouy]")

        def get_r1(word):
            # exceptional forms
            if word.startswith('gener') or word.startswith('arsen'):
                return 5
            if word.startswith('commun'):
                return 6
        
            # normal form
            pos = r_exp.match_group1_start(word, 0)
            if pos != -1:
                return pos
            return len(word)
        
        def get_r2(word):
            pos = r_exp.match_group1_start(word, get_r1(word))
            if pos != -1:
                return pos
            return len(word)
        
        def ends_with_short_syllable(word):
            if len(word) == 2:
                if ewss_exp1.test(word):
                    return True
            if ewss_exp2.test(word):
                return True
            return False
        
        def is_short_word(word):
            if ends_with_short_syllable(word):
                if get_r1(word) == len(word):
                    return True
            return False
        
        def remove_initial_apostrophe(word):
            if word.startswith("'"):
                return word[1:]
            return word
        
        def capitalize_consonant_ys(word):
            if word.startswith('y'):
                word = 'Y' + word[1:]
            return ccy_exp.sub('\g<1>Y', word)
        
        def step_0(word):
            if word.endswith("'s'"):
                return word[:-3]
            if word.endswith("'s"):
                return word[:-2]
            if word.endswith("'"):
                return word[:-1]
            return word
        
        def step_1a(word):
            if word.endswith('sses'):
                return word[:-4] + 'ss'
            if word.endswith('ied') or word.endswith('ies'):
                if len(word) > 4:
                    return word[:-3] + 'i'
                else:
                    return word[:-3] + 'ie'
            if word.endswith('us') or word.endswith('ss'):
                return word
            if word.endswith('s'):
                preceding = word[:-1]
                if s1a_exp.search(preceding):
                    return preceding
                return word
            return word

        doubles = ('bb', 'dd', 'ff', 'gg', 'mm', 'nn', 'pp', 'rr', 'tt')
        def ends_with_double(word):
            for double in doubles:
                if word.endswith(double):
                    return True
            return False
        def step_1b_helper(word):
            if word.endswith('at') or word.endswith('bl') or word.endswith('iz'):
                return word + 'e'
            if ends_with_double(word):
                return word[:-1]
            if is_short_word(word):
                return word + 'e'
            return word
        s1b_suffixes = ('ed', 'edly', 'ing', 'ingly')

        def step_1b(word, r1):
            if word.endswith('eedly'):
                if len(word) - 5 >= r1:
                    return word[:-3]
                return word
            if word.endswith('eed'):
                if len(word) - 3 >= r1:
                    return word[:-1]
                return word
        
            for suffix in s1b_suffixes:
                if word.endswith(suffix):
                    preceding = word[:-len(suffix)]
                    if s1b_exp.search(preceding):
                        return step_1b_helper(preceding)
                    return word
        
            return word
        
        def step_1c(word):
            if word.endswith('y') or word.endswith('Y'):
                if word[-2] not in 'aeiouy':
                    if len(word) > 2:
                        return word[:-1] + 'i'
            return word

        def step_2_helper(word, r1, end, repl, prev):
                if word.endswith(end):
                    if len(word) - len(end) >= r1:
                        if prev == []:
                            return word[:-len(end)] + repl
                        for p in prev:
                            if word[:-len(end)].endswith(p):
                                return word[:-len(end)] + repl
                    return word
                return None
        s2_triples = (('ization', 'ize', []),
                    ('ational', 'ate', []),
                    ('fulness', 'ful', []),
                    ('ousness', 'ous', []),
                    ('iveness', 'ive', []),
                    ('tional', 'tion', []),
                    ('biliti', 'ble', []),
                    ('lessli', 'less', []),
                    ('entli', 'ent', []),
                    ('ation', 'ate', []),
                    ('alism', 'al', []),
                    ('aliti', 'al', []),
                    ('ousli', 'ous', []),
                    ('iviti', 'ive', []),
                    ('fulli', 'ful', []),
                    ('enci', 'ence', []),
                    ('anci', 'ance', []),
                    ('abli', 'able', []),
                    ('izer', 'ize', []),
                    ('ator', 'ate', []),
                    ('alli', 'al', []),
                    ('bli', 'ble', []),
                    ('ogi', 'og', ['l']),
                    ('li', '', ['c', 'd', 'e', 'g', 'h', 'k', 'm', 'n', 'r', 't']))

        def step_2(word, r1):
            for trip in s2_triples:
                attempt = step_2_helper(word, r1, trip[0], trip[1], trip[2])
                if attempt:
                    return attempt
            return word

        def step_3_helper(word, r1, r2, end, repl, r2_necessary):
            if word.endswith(end):
                if len(word) - len(end) >= r1:
                    if not r2_necessary:
                        return word[:-len(end)] + repl
                    else:
                        if len(word) - len(end) >= r2:
                            return word[:-len(end)] + repl
                return word
            return None
        s3_triples = (('ational', 'ate', False),
                    ('tional', 'tion', False),
                    ('alize', 'al', False),
                    ('icate', 'ic', False),
                    ('iciti', 'ic', False),
                    ('ative', '', True),
                    ('ical', 'ic', False),
                    ('ness', '', False),
                    ('ful', '', False))
        def step_3(word, r1, r2):
            for trip in s3_triples:
                attempt = step_3_helper(word, r1, r2, trip[0], trip[1], trip[2])
                if attempt:
                    return attempt
            return word

        s4_delete_list = ('al', 'ance', 'ence', 'er', 'ic', 'able', 'ible', 'ant', 'ement',
                        'ment', 'ent', 'ism', 'ate', 'iti', 'ous', 'ive', 'ize')

        def step_4(word, r2):
            for end in s4_delete_list:
                if word.endswith(end):
                    if len(word) - len(end) >= r2:
                        return word[:-len(end)]
                    return word
        
            if word.endswith('sion') or word.endswith('tion'):
                if len(word) - 3 >= r2:
                    return word[:-3]
        
            return word
        
        def step_5(word, r1, r2):
            if word.endswith('l'):
                if len(word) - 1 >= r2 and word[-2] == 'l':
                    return word[:-1]
                return word
        
            if word.endswith('e'):
                if len(word) - 1 >= r2:
                    return word[:-1]
                if len(word) - 1 >= r1 and not ends_with_short_syllable(word[:-1]):
                    return word[:-1]
        
            return word
        
        def normalize_ys(word):
            return word.replace('Y', 'y')
        
        exceptional_forms = {'skis': 'ski',
                            'skies': 'sky',
                            'dying': 'die',
                            'lying': 'lie',
                            'tying': 'tie',
                            'idly': 'idl',
                            'gently': 'gentl',
                            'ugly': 'ugli',
                            'early': 'earli',
                            'only': 'onli',
                            'singly': 'singl',
                            'sky': 'sky',
                            'news': 'news',
                            'howe': 'howe',
                            'atlas': 'atlas',
                            'cosmos': 'cosmos',
                            'bias': 'bias',
                            'andes': 'andes'}
        
        exceptional_early_exit_post_1a = frozenset(['inning', 'outing', 'canning', 'herring',
                                                    'earring', 'proceed', 'exceed', 'succeed'])
        

        def _stem_word(word):
            if len(word) <= 2:
                return word
            word = remove_initial_apostrophe(word)

            # handle some exceptional forms
            if word in exceptional_forms:
                return exceptional_forms[word]

            word = capitalize_consonant_ys(word)
            r1 = get_r1(word)
            r2 = get_r2(word)
            word = step_0(word)
            word = step_1a(word)

            # handle some more exceptional forms
            if word in exceptional_early_exit_post_1a:
                return word

            word = step_1b(word, r1)
            word = step_1c(word)
            word = step_2(word, r1)
            word = step_3(word, r1, r2)
            word = step_4(word, r2)
            word = step_5(word, r1, r2)
            word = normalize_ys(word)

            return word
        return _stem_word(word)

    if input:
        try:
            list_string = input.split()

            return ' '.join([porter2(x) for x in list_string])
        except:
            return ''



@hipy.compiled_function
def fn_with_except_1():
    print(stem(not_constant('running dogs caresses easily relational')))


@hipy.compiled_function
def fn_with_except_2():
    print(stem(not_constant('')))


@hipy.compiled_function
def fn_with_except_3():
    print(stem(not_constant('skis dying national')))


@hipy.compiled_function
def fn_with_except_4():
    print(stem(not_constant('proceeding outing sky')))


@hipy.compiled_function
def fn_with_except_5():
    print(stem(not_constant('ab')))


def test_stem_with_except():
    # Ground truth for each of these obtained by running the original,
    # unmodified stem.py directly in plain Python.
    hipy.interpreter.check_prints(fn_with_except_1, """
run dog caress easili relat
""", debug=False)
    # '' hits the outer `if input:`'s implicit fall-through (no else in
    # the original source), so the whole if-statement's two branches (the
    # try/except's str-returning paths, vs this one) merge dynamically --
    # HiPy substitutes str's default value ("") for the None side rather
    # than widening to an opaque object (see VoidValue.__merge__), so
    # this prints an empty line, not "None". Plain Python's stem('')
    # does return a genuine None (nothing downstream of this compiled
    # boundary ever sees that distinction, only the sticky null flag,
    # builtin::hipy_is_null(), records that a substitution happened).
    hipy.interpreter.check_prints(fn_with_except_2, """

""", debug=False)
    hipy.interpreter.check_prints(fn_with_except_3, """
ski die nation
""", debug=False)
    hipy.interpreter.check_prints(fn_with_except_4, """
proceed outing sky
""", debug=False)
    hipy.interpreter.check_prints(fn_with_except_5, """
ab
""", debug=False)


@hipy.compiled_function
def fn_with_except_6():
    print(stem(not_constant('generalizations oscillators conditional rationalizing happiness hopefulness electrical')))


def test_stem_return_nested_in_if():
    # step_2's helper returns from an if nested in another if and otherwise carries on to the
    # code after the outer if. That continuation used to be dropped ("hopefulness" stemmed to
    # ""), see compiler.rewrite_if_return. Ground truth from the original stem.py, as above.
    hipy.interpreter.check_prints(fn_with_except_6, """
general oscil condit ration happi hope electr
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. Removing the outer try/except
# (which is genuinely part of the original algorithm here, not an
# artificially-added one the way it is in some other udfbench UDFs)
# used to expose a separate, pre-existing compiler limitation: the
# for-loop in `' '.join([porter2(x) for x in list_string])` iterates a
# genuinely dynamic (non-compile-time-constant) list, and porter2 -- a
# nested closure referenced but not assigned inside that loop -- was
# incorrectly classified as needing a runtime ir_type() to thread it
# through the generated loop function's read-only-inputs record, which
# a function/closure value doesn't have. Fixed at the Context._for
# level (hipy/context.py) by excluding compile-time-only read-only-
# inputs (like porter2 here) from that record entirely: calling one is
# just a direct C++ call to its own already-compiled function, nothing
# to pass as runtime data.


def stem_no_except(input:str)->str:
    
    def porter2(word):
        # Copyright (c) 2008 Michael Dirolf (mike at dirolf dot com)
    
        # Permission is hereby granted, free of charge, to any person
        # obtaining a copy of this software and associated documentation
        # files (the "Software"), to deal in the Software without
        # restriction, including without limitation the rights to use,
        # copy, modify, merge, publish, distribute, sublicense, and/or sell
        # copies of the Software, and to permit persons to whom the
        # Software is furnished to do so, subject to the following
        # conditions:
        
        # The above copyright notice and this permission notice shall be
        # included in all copies or substantial portions of the Software.
        
        # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
        # EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
        # OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
        # NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
        # HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
        # WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
        # FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
        # OTHER DEALINGS IN THE SOFTWARE.
        
        """An implementation of the Porter2 stemming algorithm.
        See http://snowball.tartarus.org/algorithms/english/stemmer.html

        Adapted from pyporter2 by Michael Dirolf.

        This algorithm is more correct but (at least in this implementation)
        several times slower than the original porter algorithm as implemented
        in whoosh.lang.porter.
        """

        
        r_exp = re.compile(r"[^aeiouy]*[aeiouy]+[^aeiouy](\w*)")
        ewss_exp1 = re.compile(r"^[aeiouy][^aeiouy]$")
        ewss_exp2 = re.compile(r".*[^aeiouy][aeiouy][^aeiouywxY]$")
        ccy_exp = re.compile(r"([aeiouy])y")
        s1a_exp = re.compile(r"[aeiouy].")
        s1b_exp = re.compile(r"[aeiouy]")

        def get_r1(word):
            # exceptional forms
            if word.startswith('gener') or word.startswith('arsen'):
                return 5
            if word.startswith('commun'):
                return 6
        
            # normal form
            pos = r_exp.match_group1_start(word, 0)
            if pos != -1:
                return pos
            return len(word)
        
        def get_r2(word):
            pos = r_exp.match_group1_start(word, get_r1(word))
            if pos != -1:
                return pos
            return len(word)
        
        def ends_with_short_syllable(word):
            if len(word) == 2:
                if ewss_exp1.test(word):
                    return True
            if ewss_exp2.test(word):
                return True
            return False
        
        def is_short_word(word):
            if ends_with_short_syllable(word):
                if get_r1(word) == len(word):
                    return True
            return False
        
        def remove_initial_apostrophe(word):
            if word.startswith("'"):
                return word[1:]
            return word
        
        def capitalize_consonant_ys(word):
            if word.startswith('y'):
                word = 'Y' + word[1:]
            return ccy_exp.sub('\g<1>Y', word)
        
        def step_0(word):
            if word.endswith("'s'"):
                return word[:-3]
            if word.endswith("'s"):
                return word[:-2]
            if word.endswith("'"):
                return word[:-1]
            return word
        
        def step_1a(word):
            if word.endswith('sses'):
                return word[:-4] + 'ss'
            if word.endswith('ied') or word.endswith('ies'):
                if len(word) > 4:
                    return word[:-3] + 'i'
                else:
                    return word[:-3] + 'ie'
            if word.endswith('us') or word.endswith('ss'):
                return word
            if word.endswith('s'):
                preceding = word[:-1]
                if s1a_exp.search(preceding):
                    return preceding
                return word
            return word

        doubles = ('bb', 'dd', 'ff', 'gg', 'mm', 'nn', 'pp', 'rr', 'tt')
        def ends_with_double(word):
            for double in doubles:
                if word.endswith(double):
                    return True
            return False
        def step_1b_helper(word):
            if word.endswith('at') or word.endswith('bl') or word.endswith('iz'):
                return word + 'e'
            if ends_with_double(word):
                return word[:-1]
            if is_short_word(word):
                return word + 'e'
            return word
        s1b_suffixes = ('ed', 'edly', 'ing', 'ingly')

        def step_1b(word, r1):
            if word.endswith('eedly'):
                if len(word) - 5 >= r1:
                    return word[:-3]
                return word
            if word.endswith('eed'):
                if len(word) - 3 >= r1:
                    return word[:-1]
                return word
        
            for suffix in s1b_suffixes:
                if word.endswith(suffix):
                    preceding = word[:-len(suffix)]
                    if s1b_exp.search(preceding):
                        return step_1b_helper(preceding)
                    return word
        
            return word
        
        def step_1c(word):
            if word.endswith('y') or word.endswith('Y'):
                if word[-2] not in 'aeiouy':
                    if len(word) > 2:
                        return word[:-1] + 'i'
            return word

        def step_2_helper(word, r1, end, repl, prev):
                if word.endswith(end):
                    if len(word) - len(end) >= r1:
                        if prev == []:
                            return word[:-len(end)] + repl
                        for p in prev:
                            if word[:-len(end)].endswith(p):
                                return word[:-len(end)] + repl
                    return word
                return None
        s2_triples = (('ization', 'ize', []),
                    ('ational', 'ate', []),
                    ('fulness', 'ful', []),
                    ('ousness', 'ous', []),
                    ('iveness', 'ive', []),
                    ('tional', 'tion', []),
                    ('biliti', 'ble', []),
                    ('lessli', 'less', []),
                    ('entli', 'ent', []),
                    ('ation', 'ate', []),
                    ('alism', 'al', []),
                    ('aliti', 'al', []),
                    ('ousli', 'ous', []),
                    ('iviti', 'ive', []),
                    ('fulli', 'ful', []),
                    ('enci', 'ence', []),
                    ('anci', 'ance', []),
                    ('abli', 'able', []),
                    ('izer', 'ize', []),
                    ('ator', 'ate', []),
                    ('alli', 'al', []),
                    ('bli', 'ble', []),
                    ('ogi', 'og', ['l']),
                    ('li', '', ['c', 'd', 'e', 'g', 'h', 'k', 'm', 'n', 'r', 't']))

        def step_2(word, r1):
            for trip in s2_triples:
                attempt = step_2_helper(word, r1, trip[0], trip[1], trip[2])
                if attempt:
                    return attempt
            return word

        def step_3_helper(word, r1, r2, end, repl, r2_necessary):
            if word.endswith(end):
                if len(word) - len(end) >= r1:
                    if not r2_necessary:
                        return word[:-len(end)] + repl
                    else:
                        if len(word) - len(end) >= r2:
                            return word[:-len(end)] + repl
                return word
            return None
        s3_triples = (('ational', 'ate', False),
                    ('tional', 'tion', False),
                    ('alize', 'al', False),
                    ('icate', 'ic', False),
                    ('iciti', 'ic', False),
                    ('ative', '', True),
                    ('ical', 'ic', False),
                    ('ness', '', False),
                    ('ful', '', False))
        def step_3(word, r1, r2):
            for trip in s3_triples:
                attempt = step_3_helper(word, r1, r2, trip[0], trip[1], trip[2])
                if attempt:
                    return attempt
            return word

        s4_delete_list = ('al', 'ance', 'ence', 'er', 'ic', 'able', 'ible', 'ant', 'ement',
                        'ment', 'ent', 'ism', 'ate', 'iti', 'ous', 'ive', 'ize')

        def step_4(word, r2):
            for end in s4_delete_list:
                if word.endswith(end):
                    if len(word) - len(end) >= r2:
                        return word[:-len(end)]
                    return word
        
            if word.endswith('sion') or word.endswith('tion'):
                if len(word) - 3 >= r2:
                    return word[:-3]
        
            return word
        
        def step_5(word, r1, r2):
            if word.endswith('l'):
                if len(word) - 1 >= r2 and word[-2] == 'l':
                    return word[:-1]
                return word
        
            if word.endswith('e'):
                if len(word) - 1 >= r2:
                    return word[:-1]
                if len(word) - 1 >= r1 and not ends_with_short_syllable(word[:-1]):
                    return word[:-1]
        
            return word
        
        def normalize_ys(word):
            return word.replace('Y', 'y')
        
        exceptional_forms = {'skis': 'ski',
                            'skies': 'sky',
                            'dying': 'die',
                            'lying': 'lie',
                            'tying': 'tie',
                            'idly': 'idl',
                            'gently': 'gentl',
                            'ugly': 'ugli',
                            'early': 'earli',
                            'only': 'onli',
                            'singly': 'singl',
                            'sky': 'sky',
                            'news': 'news',
                            'howe': 'howe',
                            'atlas': 'atlas',
                            'cosmos': 'cosmos',
                            'bias': 'bias',
                            'andes': 'andes'}
        
        exceptional_early_exit_post_1a = frozenset(['inning', 'outing', 'canning', 'herring',
                                                    'earring', 'proceed', 'exceed', 'succeed'])
        

        def _stem_word(word):
            if len(word) <= 2:
                return word
            word = remove_initial_apostrophe(word)

            # handle some exceptional forms
            if word in exceptional_forms:
                return exceptional_forms[word]

            word = capitalize_consonant_ys(word)
            r1 = get_r1(word)
            r2 = get_r2(word)
            word = step_0(word)
            word = step_1a(word)

            # handle some more exceptional forms
            if word in exceptional_early_exit_post_1a:
                return word

            word = step_1b(word, r1)
            word = step_1c(word)
            word = step_2(word, r1)
            word = step_3(word, r1, r2)
            word = step_4(word, r2)
            word = step_5(word, r1, r2)
            word = normalize_ys(word)

            return word
        return _stem_word(word)

    if input:
        list_string = input.split()

        return ' '.join([porter2(x) for x in list_string])




compiled_stem_no_except = hipy.compiled_function(stem_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_stem_no_except(not_constant('running dogs caresses easily relational')))


def test_stem_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. There's nothing in this input that actually raises
    # (split()/join() on a normal sentence can't fail), so this is really
    # just a second compile+run correctness check for the no-try/except
    # code path (mirrors test_addnoise.py's same situation), confirming
    # stem_no_except runs to completion and agrees with plain Python.
    hipy.interpreter.check_prints(fn_without_except, """
run dog caress easili relat
""", debug=False)
