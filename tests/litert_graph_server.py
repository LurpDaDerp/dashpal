"""Runs .tflite graphs with the LiteRT release of the interpreter that starts it, on requests read from stdin.

Used by tests/test_we2_gaze.py to run the gaze graphs with .venv-models' ai-edge-litert 2.3.0, the release that wrote
firmware/we2/models/gaze_golden.json, so the whole-stage golden test can be bit-exact. Start it as
`.venv-models/bin/python -I tests/litert_graph_server.py <graph.tflite> ...`.

Protocol, one JSON object per line:
- first line written: {"version": "<ai-edge-litert version>", "graphs": [{"inputs": [...], "outputs": [...]}, ...]} with
  each tensor's name, shape, dtype, scale and zero point, in the interpreter's own order;
- request {"g": <graph index>, "in": [<flat int list per input>]} -> reply {"out": [<flat int list per output>]};
- an empty line or end of input stops the server.
"""
import importlib.metadata
import json
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def details(d):
    sc, zp = d["quantization"]
    return dict(name=d["name"], shape=[int(x) for x in d["shape"]], dtype=np.dtype(d["dtype"]).name, scale=float(sc), zp=int(zp))


def main():
    its = []
    for path in sys.argv[1:]:
        it = Interpreter(model_path=path, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        its.append(it)
    hello = dict(version=importlib.metadata.version("ai-edge-litert"),
                 graphs=[dict(inputs=[details(d) for d in it.get_input_details()],
                              outputs=[details(d) for d in it.get_output_details()]) for it in its])
    sys.stdout.write(json.dumps(hello) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        if not line.strip():
            break
        req = json.loads(line)
        it = its[req["g"]]
        for d, x in zip(it.get_input_details(), req["in"]):
            it.set_tensor(d["index"], np.array(x, d["dtype"]).reshape(d["shape"]))
        it.invoke()
        out = [it.get_tensor(d["index"]).reshape(-1).astype(np.int64).tolist() for d in it.get_output_details()]
        sys.stdout.write(json.dumps(dict(out=out)) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
