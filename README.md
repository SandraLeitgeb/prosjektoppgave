# PDT prediction from G-code

Predicts the **Pre-D<eposition layer Temperature (PDT)** during 3D printing: the temperature of the
previous layer just before the nozzle lays new material on it, which decides how well the layers bond.
The models use only features computed from the G-code, so a part could be checked for cold spots
before it is printed. The measured temperatures (IR camera + encoders) come from Sean H. Sasson's NTNU
master thesis (2026). For a plain-language walkthrough, see [`SANDRA_README.md`](SANDRA_README.md).

## Getting started

You need [uv](https://docs.astral.sh/uv/) (it installs Python ≥ 3.12 and all packages for you).

1. **Data.** Everything the pipeline needs is in git: the G-code (`printing_data/*.bgcode`) and each
   run's training table with the measured target (`printing_data/S#/<run>/merged_data_min_115.csv`).
   The raw recordings (encoder/camera logs, video) are only in `printing_data.zip` (~9 GB unpacked);
   unpack it with `unzip printing_data.zip -d printing_data` if you need them.

2. **Train and evaluate the models** (~2 min, run from inside `gcodeOnly/`):

   ```sh
   cd gcodeOnly
   uv run python predict_pdt_gcode.py
   ```

   This trains mean / decision tree / random forest / gradient boosting / MLP models on two splits
   (A: train P1–P3, validate P4, test P5; B: leave one shape out), computes SHAP values, and writes
   everything to `gcodeOnly/predictions/` (`metrics.json`, `predictions.parquet`, ...). The results of
   the last run are already committed there, so you can skip this step and go straight to plotting.

3. **Make the plots:**

   ```sh
   uv run python plot_predictions.py
   ```

   Figures go to `gcodeOnly/predictions/figures/`. Open `gcodeOnly/pointcloud.html` in a browser to see
   measured vs predicted vs error as 3D point clouds, per split, print and model.

## Layout

| Path | What it is |
| --- | --- |
| `gcodeOnly/predict_pdt_gcode.py` | Whole pipeline: read G-code, compute features, match to measurements, train, evaluate, SHAP |
| `gcodeOnly/gcode_io.py` | Decodes Prusa binary G-code (`.bgcode`) |
| `gcodeOnly/plot_predictions.py` | Figures and the point-cloud viewer |
| `gcodeOnly/predictions/` | Output of the last run: predictions, metrics, SHAP values, figures |
| `printing_data/` | One `.bgcode` + `.3mf` per shape; one folder per recorded run in `S1/`–`S6/` |
| `RELEVANT_PAPERS.md` | Related literature |
