"""Op census of a TFLite file with the input/output tensor types of every op. Usage: $PY_TF gz_inspect.py F.tflite [-v]"""
import collections
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter


def census(path, verbose=False):
    it = Interpreter(model_path=str(path))
    c = collections.Counter()
    for op in it._get_ops_details():
        ti = [np.dtype(it._get_tensor_details(i, 0)["dtype"]).name for i in op["inputs"] if i >= 0]
        to = [np.dtype(it._get_tensor_details(i, 0)["dtype"]).name for i in op["outputs"]]
        key = f"{op['op_name']} {'/'.join(ti)} -> {'/'.join(to)}"
        c[key] += 1
        if verbose:
            print(op["index"], key, it._get_tensor_details(op["outputs"][0], 0)["name"][:60])
    return c


if __name__ == "__main__":
    for k, v in sorted(census(sys.argv[1], "-v" in sys.argv).items()):
        print(f"{v:4d}  {k}")
