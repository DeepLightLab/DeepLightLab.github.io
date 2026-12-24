"""Train downloaded models briefly on made-up spectra.

Usage: python tests/check_training.py model.py [model.py ...]
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

rng = np.random.default_rng(0)
t = np.linspace(0, 1, 200)
y = rng.normal(size=(96, 1)).astype("float32")
x = np.exp(-(((t - 0.4) / 0.08) ** 2)) * y + 0.3 * rng.normal(size=(96, 1)) * t + 0.02 * rng.normal(size=(96, 200))
x = ((x - x.mean(0)) / x.std(0)).astype("float32")[..., None]
bad = 0
for path in map(Path, sys.argv[1:]):
    keras.utils.set_random_seed(1)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    model = module.build_model(200)
    assert not getattr(model, "compiled", False), f"{path.name} is already compiled"
    before = [w.copy() for w in model.get_weights()]
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    loss = model.fit(x, y, epochs=6, batch_size=16, verbose=0).history["loss"]
    prediction = model.predict(x[:5], verbose=0)
    moved = sum(not np.array_equal(a, b) for a, b in zip(before, model.get_weights()))
    ok = np.isfinite(loss).all() and loss[-1] < loss[0] and prediction.shape == (5, 1) and np.isfinite(prediction).all()
    bad += not ok
    print("PASS" if ok else "FAIL", path.name, f"loss {loss[0]:.3f} -> {loss[-1]:.3f}, {moved} of {len(before)} weight arrays changed", flush=True)
sys.exit(bad > 0)
