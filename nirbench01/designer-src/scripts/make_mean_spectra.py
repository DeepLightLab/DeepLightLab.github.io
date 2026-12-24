"""Write one mean spectrum per benchmark dataset, for the plot in the designer.

Usage: python scripts/make_mean_spectra.py <NIRBENCH folder> <website folder>
Reads datasets/<id>/data_train.csv and writes assets/mean_spectra/<id>.csv.
The values are plain means over the training spectra, in the units of the
dataset files. Test spectra are not used.
"""
import json
import sys
from pathlib import Path

import numpy as np

bench, site = map(Path, sys.argv[1:3])
sys.path.insert(0, str(bench))
from src.data_loading import discover_datasets, load_dataset  # noqa: E402

expected = {d["id"]: d["features"] for d in json.loads((site / "data.json").read_text(encoding="utf-8"))["datasets"]}
root = bench / "datasets"
config = discover_datasets(root)
missing = sorted(set(expected) - set(config))
if missing:
    sys.exit(f"No data files for: {', '.join(missing)}")
out = site / "assets" / "mean_spectra"
out.mkdir(parents=True, exist_ok=True)
for name, features in expected.items():
    spectra, _, _, _, axis = load_dataset(name, dataset_config=config, datasets_root=root)
    mean = np.asarray(spectra, dtype=float).mean(axis=0)
    if axis is None or len(mean) != features or len(axis) != features or not np.isfinite(mean).all():
        sys.exit(f"{name}: expected {features} finite values with a wavelength each")
    rows = [f"{w:.10g},{m:.6g}" for w, m in zip(axis, mean)]
    (out / f"{name}.csv").write_text("\n".join(["wavelength_nm,mean_spectrum", *rows]) + "\n", encoding="utf-8", newline="\n")
print(f"{len(expected)} mean spectra written to {out}")
