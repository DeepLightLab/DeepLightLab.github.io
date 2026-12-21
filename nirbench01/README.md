# NIRBENCH-DL v0.1.1 dashboard

A portable HTML/CSS/JavaScript presentation matching the DeepLight Lab site's
navy/aqua palette, logo, Space Grotesk headings and Sora typography.

## Open the page

From this dashboard directory, preview the included static snapshot:

```bash
python serve.py
```

Open **http://127.0.0.1:8765/**. Use `--port 8766` if that port is occupied.
The server binds to localhost. Without a benchmark checkout, it serves the saved
snapshot without generating files or importing model packages.

For live results, point it to a benchmark checkout containing the prepared
datasets and completed result files:

```bash
python serve.py --benchmark-root BENCHMARK_REPOSITORY
```

Replace `BENCHMARK_REPOSITORY` with the checkout directory. In live mode the
browser requests `/api/results` every 30 seconds while visible, and the Refresh
button requests the current snapshot. The helper never trains models or changes
datasets or model results; it only regenerates `data.js` and `data.json`.
TabICLv2 and Causilo are withheld until their complete ten-seed results are
verified. Invalid or partially written results are omitted with a notice.

You can also open `index.html` directly from disk. It uses the included snapshot
and does not refresh from the benchmark folders. Charts and controls work offline;
Google Fonts are optional and fall back to installed sans-serif fonts.

## Refresh a portable copy

After new results finish, run from this dashboard directory:

```bash
python build_data.py --benchmark-root BENCHMARK_REPOSITORY
```

This uses `src/data_loading.py` to measure the actual cleaned train/test sizes,
and reads per-dataset metric CSVs plus `pls_baseline_benchmark.csv`. It does not
rely on the potentially older global ranking CSV. No neural-network or foundation-model package
is imported by the exporter or web server.

To place the page on the lab website, copy `index.html`, `styles.css`, `app.js`,
`data.js`, `data.json`, and `assets/` into a subdirectory such as `nirbench/`.
The page needs no npm build or external chart library. Static hosting displays
the exported snapshot; rerun the exporter and copy the two data files to update it.
The Python files are only needed for local export and preview.

## Content and comparison rules

- **Results:** 18-model ranking with PLS, TabPFN-3.5, TabICLv2 and Causilo 1.5 enabled by default, controls to exclude each baseline,
  domain filters, per-dataset RMSE/R² plots with run standard deviations,
  a complete RMSE matrix, and CSV/JSON downloads.
- **Datasets:** all 30 configurations, material/target/domain labels and cleaned
  train/test/channel counts; search and domain filters.
- **Protocol:** shared fixed splits, DL epoch selection, joint PLS preprocessing
  and latent-variable selection, and the three foundation models' ten seeded evaluations without CV.
- **Models:** all 18 methods with family filters, linked Python source,
  and original-paper citations where the architecture is paper-derived. The foundation models
  and PLS link to their upstream package source; the three NIRBENCH 1D-CNN
  baselines are identified as repository designs.
- **Sources:** updated PDF, downloadable snapshot, and source paths carried with
  each result. The PDF is copied from `preliminary_report/benchmark-report.pdf` after compilation.

The default ranking includes all 14 DL architectures plus PLS, TabPFN-3.5, TabICLv2 and Causilo 1.5. For a selected
model set and domain, every ranked model uses the **same intersection of completed
datasets**. Ranks are calculated within each dataset from mean test RMSE; ties get
average ranks. Scores are `100 × (M − rank)/(M − 1)`, averaged across those datasets.
Excluding any baseline changes M and therefore the scores.

The page does not average raw RMSE across targets with different units. Dataset
plots and the matrix use original target units. Whiskers are ±1 sample standard
deviation across final runs, not confidence intervals. PLS has one final fit and
no recorded run variability. Its displayed time covers the five-fold joint
search over nine preprocessing variants and 1–20 latent variables. DL and the
foundation models use their recorded final-evaluation timings. Initial weight
downloads and Causilo's synthetic warm-up are excluded. Workloads and software
versions differ, so these times are not controlled speed comparisons.

Dataset configurations can share underlying samples; counts are not a count of
independent collections. Display labels are maintained in `build_data.py` while
sample counts and metrics are always read from the repository. The hero illustrates
eight actual, unprocessed wheat-flour training spectra from the stored CSV.

CSV export follows the current view: ranking exports include model set and shared
dataset IDs; detail/matrix exports include underlying rows and source paths.
The JSON download exports the currently displayed snapshot, including live updates.

## Dataset citations

Citing NIRBENCH-DL does not replace citing the original sources of the datasets used.

Cite the original publication or dataset record for each dataset used, as listed in [DATASETS.md](https://github.com/DeepLightLab/NIRBENCH_DL_v0.1/blob/main/DATASETS.md).

## Files

- `index.html`, `styles.css`, `app.js`: presentation and interactions.
- `build_data.py`: traceable snapshot export; stable reads during benchmark writes.
- `serve.py`: optional localhost static preview, or read-only live results with a benchmark checkout.
- `data.js`, `data.json`: generated portable snapshot.
- `assets/lab-logo.png`: copied from the lab's supplied website.
- `assets/benchmark-report.pdf`: copied from the updated `preliminary_report/benchmark-report.pdf`.
- `assets/*.py`: inspectable Python implementations linked from the model cards.
- Model cards link to source papers or technical reports and upstream implementations;
  paper PDFs and model weights are not included in the website assets.
