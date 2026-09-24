import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


# NOTE: except is unreachable: splitnum always matches the number of parts split() produces, so the indices used are always in range, and none of the branches can otherwise fail. with_except here is really just a compile+run correctness check, not an exception-handling test.
@hipy.compiled_function
def cleandate(pubdate: str):

    if pubdate:
        try:
            if "-" in pubdate:
                splitnum = pubdate.count('-')
                pubdate_split = pubdate.split("-")
                if splitnum ==1:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + "01"
                elif splitnum ==2:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + pubdate_split[2]
                else:
                    return None
            elif "/" in pubdate:
                splitnum = pubdate.count('/')
                pubdate_split = pubdate.split("/")
                if splitnum ==1:
                    return pubdate_split[0] + "/" + pubdate_split[1] + "/" + "01"
                elif splitnum ==2:
                    return pubdate_split[0] + "-" + pubdate_split[1] + "-" + pubdate_split[2]
                else:
                    return None
            else:
                return None
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(cleandate('2020-06-15'))
    print(cleandate(not_constant('2020-06-15')))


def test_cleandate_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
2020/06/15
2020/06/15
""", debug=False)
