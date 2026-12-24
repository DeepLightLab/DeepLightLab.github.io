# NIRBENCH-DL model designer

A drag and drop designer for 1D spectral regression networks. It opens the Keras models in the website's `assets/` folder and downloads new ones as `.py` files that follow the same conventions.

This is a modified version of [BlockDL](https://github.com/Aryagm/blockdl) by Arya Manjaramkar, based on commit `1b309cd98d4655ea95b6d08f39fffa54da0e5619`. It is distributed under the Mozilla Public License 2.0 (`LICENSE.md`), like the original. Later BlockDL commits are AGPL-3.0 and are not used here.

## What changed from BlockDL

- The input is always one spectrum, `(features, 1)`. The output is always one continuous value, `Dense(1, activation="linear")`.
- The output is Keras only. A download defines `build_model(input_vector_dimension, *, name=...)` and returns an uncompiled model.
- A download never uses the file name of a built-in model, because `benchmark_newmodel.py` refuses those names. `DeepSpectra` is saved as `DeepSpectra_custom.py`.
- Multi-scale Conv1D is one block on the canvas. The download holds the parallel `Conv1D` layers and the merge (`src/lib/multi-scale.ts`), and opens as one block again.
- Each block shows its receptive field: the channels of the original spectrum that can influence one of its outputs, counting all layers before it (`src/lib/receptive-field.ts`). It is drawn on the mean spectrum of the chosen dataset.
- "Validate and download" checks the input, the output, the connections, every layer at the chosen number of channels, and the generated file (`src/lib/validate.ts`). Running a downloaded file with Python repeats the main checks in Keras.
- Existing `.py` models can be opened, including those with custom layers.
- Layers for 1D pooling, attention, regularization and the benchmark's own custom layers were added.
- The page uses the website's `styles.css` and `data.js`.

## Build

Needs Node 20 or later.

    npm install
    npm run build

Copy the files from `dist/` to `designer/` in the website folder. The website itself still needs no build step.

This folder, `designer-src/`, is the source of the built page in `designer/`. The page's footer links to it on GitHub, as the license requires, so publish both folders together.

## Adding a model to the website

The list of benchmark models comes from `../data.js`. A new model whose `codeHref` is an `assets/*.py` file appears by itself, and opens if it uses layers the designer knows.

The file is read by a small interpreter (`src/lib/python-import.ts`), not by Python. A model with a new custom layer class needs:

1. an entry in `src/lib/layer-definitions.ts`, with its settings, output shape and weight count;
2. its class name in `scripts/extract_custom_layers.py`, then `python scripts/extract_custom_layers.py <website folder>` to copy the class source.

If a custom class in `assets/` changes, run that script again and rebuild.

## Mean spectra

The plot reads `assets/mean_spectra/<dataset id>.csv` in the website folder, with the columns `wavelength_nm,mean_spectrum`. Each file is the mean of the training spectra, in the units of the dataset. To make them again, from the NIRBENCH folder with all 30 datasets:

    python scripts/make_mean_spectra.py <NIRBENCH folder> <website folder>

## Checks

Run these from this folder. The Python scripts need TensorFlow.

    npx tsx tests/export.ts <website folder> out/models
    python tests/check_keras.py <website folder> out/models
    npx tsx tests/export_layers.ts out/layers
    python tests/check_layers.py out/layers
    npx tsx tests/export_fields.ts <website folder> out/fields
    python tests/check_fields.py out/fields
    python tests/check_training.py out/models/*.py

`check_keras.py` compares each generated model with the original: weight counts, layer settings, shapes, L2 losses, and predictions with equal weights. `check_fields.py` changes each input channel in turn and compares which layer outputs react with the receptive fields in the designer. `tests/browser.mjs` drives the page in Chromium through Playwright; pass it the site's address and a folder for screenshots.
