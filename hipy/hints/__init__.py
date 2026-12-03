# ---------------------------------------------------------------------
# Hint extraction: what hints a UDF can use, and which of the predicted ones are kept.
#
#   features = extract(udf)                 the AST extractor: what in the UDF a hint can be
#                                           about -- its dynamic function calls (json.loads,
#                                           json.dumps), its string arguments and the operations
#                                           applied to them, and the static data structures it
#                                           reads (constant sets, dicts, regex patterns)
#   raw      = predictor.predict(features)  the hint predictor: likely json.loads types (top
#                                           three, most likely first), a fixed-width shape per
#                                           string argument, the share of lookups per key of a
#                                           constant set/dict
#   hints, rejected = validate(features, raw)
#                                           every hint checked against the UDF: well-formed
#                                           types, fixed-width shapes for string arguments the
#                                           UDF has, hot keys that are keys of one of its
#                                           structures; the rest dropped, with the reason
#
# The hints are what hipy.speculative and hipy.opt.structure_specialization compile with
# (benchmarking/UDFBench/extension/build_extension.py). A hint is not trusted: type and shape
# fast paths run behind guards, and hot keys change only a table's layout. A type the UDF's
# code cannot be compiled for is dropped later, by compiling it; with no hint left the UDF is
# compiled from its signature alone.
#
# The predictor is pluggable (predict.HintPredictor): FilePredictor reads the predictions from a
# JSON file (benchmarking/UDFBench/extension/predictions.json), standing in for the LLM;
# predict.prompt_input(features) is what an LLM-backed predictor is given.
# ---------------------------------------------------------------------
from hipy.hints.extract import (Features, DynamicCall, StringArgument, StaticStructure,  # noqa: F401
                                extract, extract_source)
from hipy.hints.predict import HintPredictor, FilePredictor, prompt_input              # noqa: F401
from hipy.hints.validate import validate, MAX_TYPES                                    # noqa: F401


def hints_for(pyfunc, predictor, name=None, string_args=None):
    """(features, the validated hints, the rejected ones) for `pyfunc`: the three steps above.
    `name`: the UDF's name for the predictor (default: the function's); `string_args`: the names
    of the arguments that are strings (default: those annotated `str`)."""
    features = extract(pyfunc, name=name, string_args=string_args)
    hints, rejected = validate(features, predictor.predict(features))
    return features, hints, rejected
