# ---------------------------------------------------------------------
# The hint predictor: given a UDF's extracted features, its likely
# json.loads result types, string-argument shapes and per-key lookup shares.
#
# A predictor answers with one dict per UDF, in the format of
# benchmarking/UDFBench/extension/predictions.json:
#
#   "types":    [type, ...]       json.loads's likely result types, most likely first (at most
#                                 three are used), in hipy/json_shapes.py's grammar:
#                                 "list[str]", "dict[str,str]", "list[dict[str,str]]", ...
#   "dumps":    type              for a UDF that serializes JSON but never parses it: the type of
#                                 json.dumps's argument (hipy.speculative.DUMPS_TYPES)
#   "shapes":   {arg: regex | [regex, ...]}
#                                 a string argument's likely shape, a fixed-width regex
#                                 (hipy/lib/shaped.py), or several, tried in order
#   "hot_keys": {key: share, ...} for a constant set/dict, each predicted key's share of all its
#                                 lookups; the compiler's cost model picks the hot tier from them
#
# Whatever it answers goes through hipy.hints.validate before the compiler sees it.
# ---------------------------------------------------------------------
import json


class HintPredictor:
    """predict(features) -> the hints for one UDF (the dict above; {} for none)."""

    def predict(self, features):
        raise NotImplementedError


class FilePredictor(HintPredictor):
    """Predictions read from a JSON file, {UDF name: hints}: the stand-in for the LLM.
    Keys starting with "_" are comments."""

    def __init__(self, path):
        with open(path) as f:
            self.table = {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    def predict(self, features):
        return dict(self.table.get(features.name, {}))


def prompt_input(features):
    """What a predictor is given about a UDF: its code and comments (with the module-level
    definitions it uses), and the features to predict hints for -- every key of a constant
    set/dict included."""
    return {"source": features.source, **features.to_dict()}
