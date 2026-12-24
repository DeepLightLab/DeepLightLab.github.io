"""Check shapes and weight counts of every palette layer against Keras.

Usage: python tests/check_layers.py <folder written by export_layers.ts>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
report = json.loads((folder / "report.json").read_text())
bad = 0
for item in report:
    spec = importlib.util.spec_from_file_location(item["name"], folder / f"{item['name']}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[item["name"]] = module
    try:
        spec.loader.exec_module(module)
        model = module.build_model(101)
        got = [int(sum(np.prod(w.shape) for w in ws)) for ws in (model.trainable_weights, model.non_trainable_weights)]
        # Dropout keeps a random seed state, which Keras does not list as a weight.
        shape = list(model.get_layer("tested").output.shape[1:])
        y = np.asarray(model(np.ones((2, 101, 1), "float32")))
        ok = got == [item["total"]["trainable"], item["total"]["frozen"]] and shape == item["shape"] and y.shape == (2, 1)
        message = f"{got} {shape} vs {item['total']} {item['shape']}"
    except Exception as error:
        ok, message = False, repr(error)[:300]
    if not ok:
        bad += 1
        print("BAD", item["name"], item["change"], message)
print(f"{len(report) - bad} of {len(report)} layer models match Keras")
sys.exit(bool(bad))
