"""Compare the designer's receptive fields with what Keras layers really depend on.

Usage: python tests/check_fields.py <folder written by export_fields.ts> [part/parts [name ...]]
Each input channel is changed in turn. A layer output that changes depends on it.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

folder = Path(sys.argv[1])
part, parts = map(int, (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/"))
only = sys.argv[3:]
report = [x for x in json.loads((folder / "fields.json").read_text()) if not only or x["name"].split("_")[0] in only][part::parts]
keras.config.set_floatx("float64")
keras.config.set_dtype_policy("float64")
TOLERANCE = 1e-13  # rounding depends on the place in the batch
bad = 0
for item in report:
    n = item["length"]
    spec = importlib.util.spec_from_file_location(item["name"], folder / f"{item['name']}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[item["name"]] = module
    spec.loader.exec_module(module)
    if hasattr(module, "ParametricGELU"):  # it only takes float32; GELU also works on each value separately
        module.ParametricGELU = lambda name, **_: keras.layers.Activation("gelu", name=name)
    model = module.build_model(n)
    names = [x["name"] for x in item["layers"]]
    probe = keras.Model(model.input, [model.get_layer(x).output for x in names])
    seen = [np.zeros((n, len(x["lo"])), bool) for x in item["layers"]]
    rng = np.random.default_rng(0)
    for trial in range(10):
        # New weights each time: a dead ReLU or a lost maximum hides a dependence.
        model.set_weights([rng.normal(size=w.shape) * 0.3 if w.ndim > 1 else np.abs(rng.normal(size=w.shape)) + 0.1 for w in model.get_weights()])
        x = rng.normal(size=n)
        batch = np.vstack([x, x + np.eye(n) * rng.choice([-3.0, 3.0], n)])[..., None]
        for mask, layer, y in zip(seen, item["layers"], probe(batch, training=False)):
            y = np.asarray(y).reshape(n + 1, -1)
            changed = np.abs(y[1:] - y[0]) > TOLERANCE * max(np.abs(y).max(), 1e-300)
            row = np.arange(y.shape[1]) // layer["per"]
            for r in range(mask.shape[1]):
                mask[:, r] |= changed[:, row == r].any(axis=1)
    wrong = []
    for mask, layer in zip(seen, item["layers"]):
        any_ = mask.any(axis=0)
        lo = np.where(any_, mask.argmax(axis=0), -1)
        hi = np.where(any_, n - 1 - mask[::-1].argmax(axis=0), -1)
        off = np.flatnonzero((lo != layer["lo"]) | (hi != layer["hi"]))
        if len(off):
            r = off[0]
            wrong.append(f"{layer['name']} row {r}: Keras {lo[r]}..{hi[r]}, designer {layer['lo'][r]}..{layer['hi'][r]} ({len(off)} of {len(lo)} rows)")
    bad += bool(wrong)
    print("FAIL" if wrong else "PASS", item["name"], f"{len(names)} layers", *wrong[:3], sep=" | ", flush=True)
sys.exit(bad > 0)
