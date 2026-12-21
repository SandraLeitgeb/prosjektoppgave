"""Plot the results of predict_pdt_gcode.py and build the point-cloud viewer.

Reads  gcodeOnly/predictions/{predictions.parquet, metrics.json, mlp_history.csv, shap_values.parquet}
Writes gcodeOnly/predictions/figures/*.png  and  gcodeOnly/pointcloud.html

Run from this folder:
    cd gcodeOnly && uv run python plot_predictions.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "printing_data"
PRED_DIR = HERE / "predictions"
FIG_DIR = PRED_DIR / "figures"
HTML_FILE = HERE / "pointcloud.html"

POINTS_PER_RUN = 5000  # points per cloud in the HTML viewer (keeps the file small)

# One fixed colour per model, the mean baseline in grey.
MODEL_COLORS = {"decision_tree": "#2a78d6", "random_forest": "#eb6834",
                "gradient_boosting": "#1baf7a", "mlp": "#eda100", "mean": "#8a8984"}
MEASURED_COLOR = "#2b2b29"
SPLIT_TITLES = {"A_unseen_print": "A: unseen print (test P5)",
                "B_unseen_shape": "B: unseen shape (leave one shape out)"}
VIEWER_SPLIT_TITLES = {**SPLIT_TITLES, "P6_external": "P6: external print (S6, no training)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold"})


def load():
    predictions = pd.read_parquet(PRED_DIR / "predictions.parquet")
    metrics = json.loads((PRED_DIR / "metrics.json").read_text())
    history = pd.read_csv(PRED_DIR / "mlp_history.csv")
    shap_values = pd.read_parquet(PRED_DIR / "shap_values.parquet")
    models = [c.removeprefix("pred_") for c in predictions.columns if c.startswith("pred_")]
    return predictions, metrics, history, shap_values, models


def best_model(metrics_for_split, models):
    """The model with the lowest MAE (the mean baseline does not count)."""
    return min((m for m in models if m != "mean"), key=lambda m: metrics_for_split[m]["MAE"])


# ================================================================ figures
def plot_model_comparison(metrics, models):
    """MAE per model for both splits. Split B shows each held-out shape as a dot."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    order = models[::-1]  # first model on top
    for ax, split in zip(axes, SPLIT_TITLES):
        if split == "A_unseen_print":
            mae = [metrics[split]["P5"][m]["MAE"] for m in order]
            rmse = [metrics[split]["P5"][m]["RMSE"] for m in order]
        else:
            mae = [metrics["B_unseen_shape_mean"][m]["MAE"] for m in order]
            rmse = [metrics["B_unseen_shape_mean"][m]["RMSE"] for m in order]
        y = np.arange(len(order))
        ax.barh(y, mae, height=0.6, color=[MODEL_COLORS.get(m, "#8a8984") for m in order])
        label_x = list(mae)
        if split == "B_unseen_shape":
            for i, m in enumerate(order):
                fold_mae = [metrics[split][f][m]["MAE"] for f in metrics[split]]
                ax.scatter(fold_mae, [y[i]] * len(fold_mae), s=16, color="white", edgecolor="#333", zorder=3)
                label_x[i] = max(mae[i], *fold_mae)
        for yi, x, a, r in zip(y, label_x, mae, rmse):
            ax.text(x + 0.3, yi, f"MAE {a:.1f}  (RMSE {r:.1f})", va="center", fontsize=9, color="#555")
        ax.set_yticks(y, order)
        ax.set_title(SPLIT_TITLES[split])
        ax.set_xlabel("MAE on unseen data [°C]")
        ax.grid(axis="y", visible=False)
    axes[1].set_xlim(0, max(ax.get_xlim()[1] for ax in axes) * 1.25)
    fig.suptitle("G-code-only PDT models: error on unseen data (dots = held-out shape)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "1_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_measured(predictions, metrics, models):
    """Hexbin of predicted vs measured for the best model in each split."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, split in zip(axes, SPLIT_TITLES):
        scores = metrics[split]["P5"] if split == "A_unseen_print" else metrics["B_unseen_shape_mean"]
        model = best_model(scores, models)
        rows = predictions[predictions.split == split]
        hb = ax.hexbin(rows.p_temp, rows[f"pred_{model}"], gridsize=60, bins="log", cmap="Blues",
                       extent=(110, 260, 110, 260), mincnt=1)
        ax.plot([110, 260], [110, 260], color="#eb6834", lw=1.2, label="perfect prediction")
        ax.set_xlim(110, 260)
        ax.set_ylim(110, 260)
        ax.set_aspect("equal")
        ax.set_xlabel("measured PDT [°C]")
        ax.set_ylabel("predicted PDT [°C]")
        ax.set_title(f"{SPLIT_TITLES[split]}\n{model}: MAE {scores[model]['MAE']:.1f} °C, "
                     f"R² {scores[model]['R2']:.2f}")
        ax.legend(loc="upper left", frameon=False)
        fig.colorbar(hb, ax=ax, label="rows (log)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "2_predicted_vs_measured.png", dpi=150)
    plt.close(fig)


def plot_per_print_mae(metrics, models):
    """Heatmap of MAE per model and held-out print."""
    a = {m: metrics["A_unseen_print"]["P5"][m]["per_print_MAE"] for m in models}
    b = {m: {} for m in models}
    for fold in metrics["B_unseen_shape"].values():
        for m in models:
            b[m].update(fold[m]["per_print_MAE"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw={"height_ratios": [1, 1]})
    for ax, (split, table) in zip(axes, [("A_unseen_print", a), ("B_unseen_shape", b)]):
        frame = pd.DataFrame(table).T.loc[models]
        frame = frame[sorted(frame.columns)]
        image = ax.imshow(frame.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=20)
        for i in range(frame.shape[0]):
            for j in range(frame.shape[1]):
                value = frame.iat[i, j]
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if value > 12 else "#222")
        short = [c.split("_")[0] + "_" + c.split("_")[-1] for c in frame.columns]
        ax.set_xticks(range(len(short)), short, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(models)), models)
        ax.grid(False)
        ax.set_title(SPLIT_TITLES[split])
        fig.colorbar(image, ax=ax, label="MAE [°C]", shrink=0.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "3_per_print_mae.png", dpi=150)
    plt.close(fig)


def plot_layer_traces(predictions, models):
    """Mean measured vs predicted PDT per layer for one held-out print (the S2 P5 print)."""
    run = sorted(r for r in predictions.run.unique() if r.startswith("S2") and r.endswith("P5"))[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, split in zip(axes, SPLIT_TITLES):
        rows = predictions[(predictions.split == split) & (predictions.run == run)]
        per_layer = rows.groupby("layer")[["Z", "p_temp"] + [f"pred_{m}" for m in models]].mean()
        ax.plot(per_layer.Z, per_layer.p_temp, color=MEASURED_COLOR, lw=2, label="measured")
        for m in models:
            if m != "mean":
                ax.plot(per_layer.Z, per_layer[f"pred_{m}"], color=MODEL_COLORS.get(m), lw=1.2, label=m)
        ax.set_ylabel("layer-mean PDT [°C]")
        ax.set_title(f"{SPLIT_TITLES[split]}: {run}")
    axes[0].legend(ncol=5, frameon=False, loc="lower right", fontsize=9)
    axes[1].set_xlabel("height Z [mm]")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "4_layer_traces.png", dpi=150)
    plt.close(fig)


def plot_mlp_history(history):
    """MLP training and validation MAE per epoch for each split/fold."""
    groups = list(history.groupby(["split", "fold"], sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(2.4 * len(groups), 2.8), sharey=True)
    for ax, ((split, fold), h) in zip(np.atleast_1d(axes), groups):
        ax.plot(h.epoch, h.train_mae, color="#2a78d6", lw=1.5, label="train")
        ax.plot(h.epoch, h.val_mae, color="#eb6834", lw=1.5, label="validation (P4)")
        ax.set_title(f"{split[0]}: {fold}")
        ax.set_xlabel("epoch")
    np.atleast_1d(axes)[0].set_ylabel("MAE [°C]")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "5_mlp_history.png", dpi=150)
    plt.close(fig)


def shap_features(shap_values):
    """Feature names, most important first (mean |SHAP| over all models and folds)."""
    features = [c.removeprefix("shap_") for c in shap_values.columns if c.startswith("shap_")]
    importance = {f: shap_values[f"shap_{f}"].abs().mean() for f in features}
    return sorted(features, key=importance.get, reverse=True)


def plot_shap_importance(shap_values):
    """Mean |SHAP| per feature and model: how many degC a feature moves the prediction on average."""
    features = shap_features(shap_values)
    models = list(shap_values.model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(features) + 1.5), sharey=True)
    y = np.arange(len(features))[::-1]  # most important on top
    height = 0.8 / len(models)
    for ax, split in zip(axes, SPLIT_TITLES):
        rows = shap_values[shap_values.split == split]
        for i, m in enumerate(models):
            importance = [rows.loc[rows.model == m, f"shap_{f}"].abs().mean() for f in features]
            ax.barh(y + (len(models) / 2 - i - 0.5) * height, importance, height=height,
                    color=MODEL_COLORS.get(m, "#8a8984"), label=m)
        ax.set_yticks(y, features)
        ax.set_title(SPLIT_TITLES[split])
        ax.set_xlabel("mean |SHAP value| [°C]")
        ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Feature importance per model (SHAP, test rows)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "6_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_beeswarm(shap_values, split="A_unseen_print"):
    """One dot per test row and feature: x = SHAP value, colour = feature value (low blue, high red)."""
    features = shap_features(shap_values)
    rows = shap_values[shap_values.split == split]
    models = list(rows.model.unique())
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 0.38 * len(features) + 1.5),
                             sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        model_rows = rows[rows.model == m]
        for i, f in enumerate(features):
            value = model_rows[f].rank(pct=True)  # colour by rank, so every feature uses the full scale
            jitter = rng.uniform(-0.3, 0.3, len(model_rows))
            dots = ax.scatter(model_rows[f"shap_{f}"], len(features) - 1 - i + jitter, c=value,
                              cmap="coolwarm", s=3, alpha=0.6, linewidths=0, rasterized=True)
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_yticks(range(len(features))[::-1], features)
        ax.set_title(m, color=MODEL_COLORS.get(m, "#333"))
        ax.set_xlabel("SHAP value [°C]")
        ax.grid(axis="y", visible=False)
    colorbar = fig.colorbar(dots, ax=axes, shrink=0.5, pad=0.01, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["low", "high"])
    colorbar.set_label("feature value")
    fig.suptitle(f"SHAP values per test row, {SPLIT_TITLES[split]}  (right of 0 = predicted hotter)")
    fig.savefig(FIG_DIR / "7_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ===================================================== point-cloud viewer
def run_scaling(original):
    """Same centring/scaling as the visualization_min_115.html files (made with pydeck)."""
    center = original[["X", "Y", "Z"]].mean().to_numpy()
    scale = float(np.ptp(original[["X", "Y", "Z"]].to_numpy(), axis=0).max()) or 1.0
    return center, scale


def thin_out(frame, n):
    """Every k-th row so the cloud keeps its shape but has at most n points."""
    return frame.iloc[:: max(1, len(frame) // n)]


def build_viewer_data(predictions, metrics, models):
    """Collect the data the HTML page needs, rounded to keep the file small."""
    runs = {}
    for run in sorted(predictions.run.unique()):
        original = pd.read_csv(next(DATA_DIR.glob(f"*/{run}/merged_data_min_115.csv")))
        center, scale = run_scaling(original)
        points = thin_out(original, POINTS_PER_RUN)
        scaled = (points[["X", "Y", "Z"]].to_numpy() - center) / scale * 100
        runs[run] = {"center": center.round(3).tolist(), "scale": scale,
                     "measured": np.column_stack([scaled.round(1), points.p_temp.round(1)]).tolist()}

    splits = {}
    for split in predictions.split.unique():
        splits[split] = {}
        for run, rows in predictions[predictions.split == split].groupby("run"):
            rows = thin_out(rows, POINTS_PER_RUN)
            center, scale = np.array(runs[run]["center"]), runs[run]["scale"]
            scaled = (rows[["X", "Y", "Z"]].to_numpy() - center) / scale * 100
            columns = [rows.p_temp.round(1)] + [rows[f"pred_{m}"].round(1) for m in models]
            fold = rows.fold.iloc[0]
            per_print = {m: round(metrics[split][fold][m]["per_print_MAE"][run], 2) for m in models}
            splits[split][run] = {"fold": fold, "mae": per_print,
                                  "points": np.column_stack([scaled.round(1)] + columns).tolist()}

    titles = {split: VIEWER_SPLIT_TITLES[split] for split in splits}
    return {"models": models, "runs": runs, "splits": splits, "splitTitles": titles}


def write_viewer(data):
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    HTML_FILE.write_text(html)
    print(f"Wrote {HTML_FILE} ({HTML_FILE.stat().st_size / 1e6:.1f} MB)")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDT Point Clouds</title>
<script src="https://unpkg.com/deck.gl@8.9.36/dist.min.js"></script>
<style>
  :root { --bg:#fcfcfb; --panel:#ffffff; --text:#1f1f1d; --muted:#6b6a64; --border:#e3e2dc; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#1a1a19; --panel:#222220; --text:#f0efec; --muted:#a9a89f; --border:#383835; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 system-ui, sans-serif; }
  header { padding:12px 16px; display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center;
           border-bottom:1px solid var(--border); }
  h1 { font-size:16px; margin:0 12px 0 0; }
  label { color:var(--muted); font-size:13px; }
  select { margin-left:6px; font:inherit; padding:3px 6px; background:var(--panel); color:var(--text);
           border:1px solid var(--border); border-radius:6px; }
  #stats { color:var(--muted); font-size:13px; }
  main { display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; padding:12px 16px; }
  @media (max-width: 900px) { main { grid-template-columns:1fr; } }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  .panel h2 { font-size:14px; margin:0; padding:8px 12px; border-bottom:1px solid var(--border); }
  .view { position:relative; height:62vh; min-height:340px; }
  .legend { padding:8px 12px; font-size:12px; color:var(--muted); }
  .bar { height:10px; border-radius:3px; margin-bottom:2px; }
  .ticks { display:flex; justify-content:space-between; }
  .note { padding:0 16px 16px; color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>PDT: measured vs G-code-only prediction</h1>
  <label>Split<select id="split"></select></label>
  <label>Print<select id="run"></select></label>
  <label>Model<select id="model"></select></label>
  <span id="stats"></span>
</header>
<main>
  <section class="panel"><h2>Measured (merged_data_min_115.csv)</h2><div class="view" id="v0"></div>
    <div class="legend"><div class="bar temp"></div><div class="ticks"><span>60 °C</span><span>155</span><span>250 °C</span></div></div></section>
  <section class="panel"><h2 id="predTitle">Predicted</h2><div class="view" id="v1"></div>
    <div class="legend"><div class="bar temp"></div><div class="ticks"><span>60 °C</span><span>155</span><span>250 °C</span></div></div></section>
  <section class="panel"><h2>Error (predicted − measured)</h2><div class="view" id="v2"></div>
    <div class="legend"><div class="bar" id="errBar"></div><div class="ticks"><span>−30 °C (too cold)</span><span>0</span><span>+30 °C (too hot)</span></div></div></section>
</main>
<p class="note">Drag to rotate, scroll to zoom; the three views move together. Measured shows all rows of the
original merged file (same colours as visualization_min_115.html). Predicted and error show the rows that were
used for testing (Z ≥ 4 mm and matched to the G-code). Points are thinned to at most a few thousand per print.</p>
<script>
const DATA = __DATA__;

// Same blue -> red mapping as visualization_min_115.html (60-250 °C).
function tempColor(t) {
  const n = Math.min(1, Math.max(0, (t - 60) / 190));
  return [255 * n, 0, 255 * (1 - n), 220];
}
// Diverging blue - gray - red for the error, ±30 °C.
function errorColor(e) {
  const n = Math.min(1, Math.max(-1, e / 30)), gray = [190, 190, 186];
  const pole = n < 0 ? [42, 120, 214] : [214, 52, 40], f = Math.abs(n);
  return [0, 1, 2].map(i => gray[i] + (pole[i] - gray[i]) * f).concat(230);
}
document.querySelectorAll('.bar.temp').forEach(el =>
  el.style.background = 'linear-gradient(to right, rgb(0,0,255), rgb(255,0,0))');
document.getElementById('errBar').style.background =
  'linear-gradient(to right, rgb(42,120,214), rgb(190,190,186) 50%, rgb(214,52,40))';

const splitSel = document.getElementById('split'), runSel = document.getElementById('run'),
      modelSel = document.getElementById('model');
function fill(select, values, labels) {
  const keep = select.value;
  select.innerHTML = values.map((v, i) => `<option value="${v}">${labels ? labels[i] : v}</option>`).join('');
  if (values.includes(keep)) select.value = keep;
}
fill(splitSel, Object.keys(DATA.splits), Object.keys(DATA.splits).map(s => DATA.splitTitles[s]));
fill(modelSel, DATA.models);
modelSel.value = DATA.models.includes('random_forest') ? 'random_forest' : DATA.models[0];

// One shared camera for all three views.
let viewState = { target: [0, 0, 0], rotationOrbit: 90, rotationX: 20, zoom: 2.2, minZoom: 0, maxZoom: 10 };
const decks = ['v0', 'v1', 'v2'].map(id => new deck.Deck({
  parent: document.getElementById(id),
  views: new deck.OrbitView({ orbitAxis: 'Z' }),
  initialViewState: viewState,
  controller: true,
  onViewStateChange: ({ viewState: vs }) => {
    viewState = vs;
    decks.forEach(d => d.setProps({ viewState }));
    return vs;
  },
  getTooltip: ({ object }) => object && { text: object.tip },
  layers: [],
}));

function toMm(p, run) {
  const r = DATA.runs[run];
  return [0, 1, 2].map(i => (p[i] / 100 * r.scale + r.center[i]).toFixed(2));
}
function cloud(id, points) {
  return new deck.PointCloudLayer({ id, data: points, getPosition: d => d.position,
    getColor: d => d.color, pointSize: 3, pickable: true });
}

function update() {
  const split = splitSel.value;
  fill(runSel, Object.keys(DATA.splits[split]));
  const run = runSel.value, model = modelSel.value, m = DATA.models.indexOf(model);
  const entry = DATA.splits[split][run];

  const measured = DATA.runs[run].measured.map(p => {
    const [x, y, z] = toMm(p, run);
    return { position: p.slice(0, 3), color: tempColor(p[3]),
             tip: `X ${x}  Y ${y}  Z ${z}\nmeasured ${p[3].toFixed(1)} °C` };
  });
  const predicted = [], error = [];
  for (const p of entry.points) {
    const pred = p[4 + m], meas = p[3], [x, y, z] = toMm(p, run);
    const tip = `X ${x}  Y ${y}  Z ${z}\nmeasured ${meas.toFixed(1)} °C\npredicted ${pred.toFixed(1)} °C\n` +
                `error ${(pred - meas).toFixed(1)} °C`;
    predicted.push({ position: p.slice(0, 3), color: tempColor(pred), tip });
    error.push({ position: p.slice(0, 3), color: errorColor(pred - meas), tip });
  }
  decks[0].setProps({ layers: [cloud('measured', measured)] });
  decks[1].setProps({ layers: [cloud('predicted', predicted)] });
  decks[2].setProps({ layers: [cloud('error', error)] });
  document.getElementById('predTitle').textContent = `Predicted (${model})`;
  document.getElementById('stats').textContent =
    `held-out fold ${entry.fold} · MAE on this print: ${entry.mae[model].toFixed(2)} °C`;
}
splitSel.onchange = runSel.onchange = modelSel.onchange = update;
update();
</script>
</body>
</html>
"""


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    predictions, metrics, history, shap_values, models = load()
    plot_model_comparison(metrics, models)
    plot_predicted_vs_measured(predictions, metrics, models)
    plot_per_print_mae(metrics, models)
    plot_layer_traces(predictions, models)
    plot_mlp_history(history)
    plot_shap_importance(shap_values)
    plot_shap_beeswarm(shap_values)
    print(f"Wrote figures to {FIG_DIR}")
    write_viewer(build_viewer_data(predictions, metrics, models))


if __name__ == "__main__":
    main()
