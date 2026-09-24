import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant


# NOTE: except is unreachable: split("::")[0] on a string that's already confirmed to contain "::" always has at least one part.
@hipy.compiled_function
def extractfunder(project:str):

    if project:
        try:
            if '::' in project:
                return project.split("::")[0]
            else:
                return None
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(extractfunder('FUNDER::CLASS::PROJ123'))
    print(extractfunder(not_constant('FUNDER::CLASS::PROJ123')))


def test_extractfunder_with_except():
    hipy.interpreter.check_prints(fn_with_except, """
FUNDER
FUNDER
""", debug=False)
