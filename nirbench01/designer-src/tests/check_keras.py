"""Compare each generated model with the original Keras model from assets/.

Usage: python tests/check_keras.py <website folder> <folder written by export.ts> [model id ...]
For every benchmark spectrum length: weight counts against the designer's own.
At three lengths: layer settings, output shapes, L2 losses and predictions with equal weights.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

site, generated = Path(sys.argv[1]), Path(sys.argv[2])
IGNORED = {"name", "dtype", "registered_name", "build_config", "input_dim", "n_channels"}


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[tag] = module
    spec.loader.exec_module(module)
    return module


def config(layer, length):
    c = {k: v for k, v in layer.get_config().items() if k not in IGNORED}
    if type(layer).__name__ == "Reshape":
        c["target_shape"] = tuple(-1 if d == length else d for d in c["target_shape"])
    if type(layer).__name__ == "InputLayer":
        c = {}
    for k, v in c.items():
        if isinstance(v, dict) and str(v.get("registered_name", "")).endswith("_gelu"):
            c[k] = "gelu"  # SpectraTr wraps tf.nn.gelu in a function
        if k == "use_positional_encoding":
            c[k] = bool(v)
    return json.loads(json.dumps(c, default=str))


def count(weights):
    return int(sum(np.prod(w.shape) for w in weights))


bad = 0
only = set(sys.argv[3:])
for item in json.loads((generated / "report.json").read_text()):
    if only and item["id"] not in only:
        continue
    problems = []
    old = load(site / "assets" / item["file"], "old_" + Path(item["file"]).stem)
    new = load(generated / item["file"], "new_" + Path(item["file"]).stem)
    old_builder = getattr(old, item["builder"])
    lengths = list(item["counts"])
    for text in lengths:
        n = int(text)
        keras.backend.clear_session()
        extra = {}
        if item["id"] == "MarkSpectra":
            extra["mark_indices"] = new._evenly_spaced_marks(n, 0.3)
        expected = item["counts"][text]
        try:
            a = old_builder(n, **extra)
        except ValueError as error:
            if isinstance(expected, dict):
                problems.append(f"{n}: original refuses, designer accepts: {error}")
            continue
        if not isinstance(expected, dict):
            problems.append(f"{n}: designer refuses: {expected}")
            continue
        b = new.build_model(n)
        for model, who in ((a, "original"), (b, "download")):
            got = (count(model.trainable_weights), count(model.non_trainable_weights))
            if got != (expected["trainable"], expected["frozen"]):
                problems.append(f"{n}: {who} has {got} weights, designer says {expected}")
        if b.input_shape != (None, n, 1) or b.output_shape != (None, 1) or getattr(b, "optimizer", None):
            problems.append(f"{n}: contract {b.input_shape} -> {b.output_shape}")
        if text not in (lengths[0], "700", lengths[-1]):
            continue
        if item["id"] == "DeepSpectra":  # layers are unnamed there: pair them by order of creation
            pairs = {}
            for tag, model in (("a", a), ("b", b)):
                key = lambda l: [int(d) if d else -1 for d in [l.name.rpartition("_")[2] if l.name[-1].isdigit() and "_" in l.name and l.name.rpartition("_")[2].isdigit() else ""]]
                pairs[tag] = {}
                for l in sorted(model.layers, key=key):
                    kind = type(l).__name__
                    pairs[tag][f"{kind}#{sum(k.startswith(kind + '#') for k in pairs[tag])}"] = l
            left, right = pairs["a"], pairs["b"]
        else:
            left, right = {l.name: l for l in a.layers}, {l.name: l for l in b.layers}
        if set(left) != set(right):
            problems.append(f"{n}: layer names differ {set(left) ^ set(right)}")
            continue
        for name, layer in left.items():
            other = right[name]
            if type(layer).__name__ != type(other).__name__:
                problems.append(f"{n}/{name}: type {type(layer).__name__} vs {type(other).__name__}")
            ca, cb = config(layer, n), config(other, n)
            for k in ca.keys() | cb.keys():
                if ca.get(k) != cb.get(k):
                    problems.append(f"{n}/{name}.{k}: {ca.get(k)} vs {cb.get(k)}")
            if n == 700 and type(layer).__name__ != "InputLayer":
                if list(other.output.shape[1:]) != item["shapes"][other.name]:
                    problems.append(f"{name}: shape {other.output.shape} vs {item['shapes'][other.name]}")
            other.set_weights(layer.get_weights())
        x = np.random.default_rng(1).normal(size=(3, n, 1)).astype("float32")
        ya = np.asarray(a(x[..., 0] if len(a.input_shape) == 2 else x, training=False))
        yb = np.asarray(b(x, training=False))
        if not np.array_equal(ya, yb):
            problems.append(f"{n}: predictions differ by {np.abs(ya - yb).max():.2e}")
        la, lb = float(sum(a.losses)), float(sum(b.losses))
        if abs(la - lb) > 1e-6 * max(1, abs(la)):
            problems.append(f"{n}: L2 losses {la} vs {lb}")
    bad += bool(problems)
    print(("BAD " if problems else "ok  ") + item["id"], len(lengths), "lengths", *problems[:8], sep="\n     " if problems else " ", flush=True)
sys.exit(bool(bad))
