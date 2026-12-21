"""Predict the pre-deposition temperature (PDT, `p_temp`) from the G-code alone.

The idea: everything the model sees is computed from the planned toolpath in the
`.bgcode` files (where and when material is deposited). The measured CSV
(`merged_data_min_115.csv`) is only used to find *where on the toolpath* each
camera reading was taken, and as the target value.

Steps (one section each below):
  1. Read the G-code and cut it into small, timed samples along the toolpath.
  2. Compute G-code-only features for every sample.
  3. Load each measured run and match every row to a G-code sample.
  4. Train simple models (decision tree, random forest, gradient boosting, MLP).
  5. SHAP values: which features each model relies on (saved for plot_predictions.py).
  6. Evaluate on two splits and save predictions + metrics in gcodeOnly/predictions/.
       A: unseen print  -> train P1-P3, validate P4, test P5
       B: unseen shape  -> leave one shape out (one fold per shape)

Run from this folder:
    cd gcodeOnly && uv run python predict_pdt_gcode.py
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from scipy.spatial import cKDTree
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from gcode_io import read_gcode  # decodes Prusa binary .bgcode (gcode_io.py next to this file)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

# ----------------------------------------------------------------- settings
DATA_DIR = PROJECT / "printing_data"
OUT_DIR = HERE / "predictions"
SHAPES = ["S1", "S2", "S3", "S4", "S5", "S6"]
TRAINING_SHAPES = ["S1", "S2", "S3", "S4", "S5"]

LAYER_HEIGHT = 0.3           # mm, from the slicer settings
SAMPLE_SPACING = 0.25        # mm between samples along the toolpath
LOOK_AHEAD = 2.5             # mm, the camera pixel sits this far ahead of the nozzle
SLOT_SPACING = 60.0          # mm, parts on a plate sit in Y slots this far apart
NUM_PIXELS = 13              # camera pixels p0..p12 in the half-oval ahead of the nozzle
SKIP_ROLES = {"Custom", "Skirt/Brim", "Skirt", "Wipe tower"}  # not part of the specimen

MAX_MATCH_DISTANCE = 1.0     # mm, drop rows that are further than this from the toolpath
MAX_DIRECTION_ANGLE = 45     # degrees, encoder and G-code direction must agree this well
MIN_Z = 4.0                  # mm, first ~13 layers have nozzle reflections
NO_MATERIAL_SECONDS = 120.0  # value used when there is no material below / nearby
NO_MATERIAL_DISTANCE = 5.0   # mm, same idea for distances

TRAIN_ROWS_PER_PRINT = 8000  # equal number of rows from each print, so no print dominates
VAL_ROWS_PER_PRINT = 4000
SEED = 0
SHAP_ROWS = 400              # test rows explained per model and fold (SHAP is slow)
SHAP_BACKGROUND_ROWS = 100   # training rows that stand for "feature unknown"

# "Measurement point" = the spot LOOK_AHEAD mm in front of the nozzle that the camera reads.
FEATURES = [
    "layer_number",                        # layer index from the G-code (0 = first layer on the bed)
    "height_mm",                           # nozzle Z height of the layer being printed
    "seconds_since_print_start",           # planned time since the first layer started
    "seconds_into_layer",                  # planned time since the current layer started
    "previous_layer_seconds",              # how long the previous layer took (short = less time to cool)
    "seconds_since_layer_below",           # age of the material the camera is looking at: time since the
                                           #   nearest point of the layer below was printed
    "seconds_since_two_layers_below",      # same, but for the layer two below (heat stored deeper down)
    "seconds_since_neighbour_same_layer",  # time since the youngest line on the current layer within 1 mm
                                           #   of the measurement point was printed (a fresh line heats it)
    "distance_to_layer_below_mm",          # distance from the measurement point to the nearest toolpath
                                           #   of the layer below (large = camera may look past the part)
    "material_below_count",                # number of layer-below samples within 1.5 mm of the measurement
                                           #   point: how much material is under the spot (edge vs middle)
    "distance_to_outline_mm",              # distance to the nearest perimeter line of the layer below
                                           #   (edges lose heat faster than the middle)
    "x_from_center_mm",                    # measurement point X relative to the center of the layer
    "y_from_center_mm",                    # measurement point Y relative to the center of the layer
    "direction_cos",                       # X component of the unit travel direction
    "direction_sin",                       # Y component of the unit travel direction
    "pixel_index",                         # which camera pixel p0..p12 is used for this travel direction
                                           #   (P0/P12 read ~10 °C hot)
    "speed_mm_s",                          # planned print speed from the G-code feedrate
    "is_perimeter",                        # 1 if the nozzle is printing a perimeter (outer wall), 0 for infill
]


# ======================================================== 1. Read the G-code
def find_bgcode(shape):
    """There is one .bgcode per shape, e.g. printing_data/s1_0.6n_....bgcode."""
    return next(DATA_DIR.glob(f"{shape.lower()}_*.bgcode"))


def parse_gcode(path):
    """Return a table of extrusion moves with their planned start and end time.

    The planned time is the move length divided by the feedrate, summed over all
    moves (travel included). It ignores acceleration, but the print is slow
    (~4 mm/s), so it is a good approximation of when each point is printed.
    """
    x = y = z = e = 0.0
    feed = 0.0                 # mm/min
    time = 0.0                 # s since start of file
    layer = -1                 # -1 = before the first layer (purge line etc.)
    role = ""
    absolute_xyz, relative_e = True, True
    moves = []

    for line in read_gcode(path).splitlines():
        if line.startswith(";LAYER_CHANGE"):
            layer += 1
            continue
        if line.startswith(";TYPE:"):
            role = line[len(";TYPE:"):].strip()
            continue

        words = line.split(";")[0].split()
        if not words:
            continue
        command = words[0]
        values = {w[0]: float(w[1:]) for w in words[1:] if w[0] in "XYZEFPS" and len(w) > 1}

        if command == "G90":
            absolute_xyz = True
        elif command == "G91":
            absolute_xyz = False
        elif command == "M82":
            relative_e = False
        elif command == "M83":
            relative_e = True
        elif command == "G92" and "E" in values:
            e = values["E"]
        elif command == "G4":  # dwell: P in ms, S in s
            time += values.get("P", 0) / 1000 + values.get("S", 0)
        elif command in ("G0", "G1"):
            feed = values.get("F", feed)
            if absolute_xyz:
                new_x, new_y, new_z = values.get("X", x), values.get("Y", y), values.get("Z", z)
            else:
                new_x, new_y, new_z = x + values.get("X", 0), y + values.get("Y", 0), z + values.get("Z", 0)
            if relative_e:
                extruded = values.get("E", 0.0)
            else:
                extruded = values.get("E", e) - e
                e = values.get("E", e)

            length = math.dist((x, y, z), (new_x, new_y, new_z))
            duration = (length if length > 0 else abs(extruded)) / (feed / 60) if feed > 0 else 0.0
            xy_length = math.dist((x, y), (new_x, new_y))
            if extruded > 0 and xy_length > 0 and layer >= 0 and role not in SKIP_ROLES:
                moves.append(dict(x0=x, y0=y, x1=new_x, y1=new_y, z=new_z, layer=layer,
                                  t0=time, t1=time + duration, speed=feed / 60, role=role))
            time += duration
            x, y, z = new_x, new_y, new_z

    return pd.DataFrame(moves)


def moves_to_samples(moves):
    """Cut every extrusion move into points ~SAMPLE_SPACING apart, each with a time."""
    rows = []
    for m in moves.itertuples():
        dx, dy = m.x1 - m.x0, m.y1 - m.y0
        length = math.hypot(dx, dy)
        n = max(1, math.ceil(length / SAMPLE_SPACING))
        for k in range(n):
            f = (k + 0.5) / n
            rows.append(dict(x=m.x0 + f * dx, y=m.y0 + f * dy, z=m.z, layer=m.layer,
                             t=m.t0 + f * (m.t1 - m.t0), dir_x=dx / length, dir_y=dy / length,
                             speed=m.speed, is_perimeter=float("perimeter" in m.role.lower())))
    return pd.DataFrame(rows)


# ================================================ 2. G-code-only features
def pixel_from_direction(dir_x, dir_y):
    """Which camera pixel looks ahead of the nozzle (same formula that chose p_index in the merged CSV)."""
    angle = np.degrees(np.arctan2(dir_y, dir_x)).clip(-90, 90)
    return np.round((90 - angle) / 180 * (NUM_PIXELS - 1)).clip(0, NUM_PIXELS - 1)


def gcode_features(samples):
    """Add the model features to every G-code sample.

    The camera looks at the previous layer LOOK_AHEAD mm in front of the nozzle,
    so most features describe that "measurement point", not the nozzle itself.
    """
    s = samples.copy()
    s["mx"] = s.x + LOOK_AHEAD * s.dir_x  # measurement point
    s["my"] = s.y + LOOK_AHEAD * s.dir_y

    layer_start = s.groupby("layer").t.min()
    layer_duration = s.groupby("layer").t.max() - layer_start

    s["layer_number"] = s.layer
    s["height_mm"] = s.z
    s["seconds_since_print_start"] = s.t - layer_start.iloc[0]
    s["seconds_into_layer"] = s.t - s.layer.map(layer_start)
    s["previous_layer_seconds"] = s.layer.map(lambda L: layer_duration.get(L - 1, NO_MATERIAL_SECONDS))
    s["direction_cos"] = s.dir_x
    s["direction_sin"] = s.dir_y
    s["pixel_index"] = pixel_from_direction(s.dir_x, s.dir_y)
    s["speed_mm_s"] = s.speed

    # Defaults for the first layers, where there is no material below.
    for name in ["seconds_since_layer_below", "seconds_since_two_layers_below",
                 "seconds_since_neighbour_same_layer"]:
        s[name] = NO_MATERIAL_SECONDS
    for name in ["distance_to_layer_below_mm", "distance_to_outline_mm"]:
        s[name] = NO_MATERIAL_DISTANCE
    s["material_below_count"] = 0.0

    layers = {L: g for L, g in s.groupby("layer")}
    for L, here in layers.items():
        points = here[["mx", "my"]].to_numpy()
        now = here.t.to_numpy()

        s.loc[here.index, "x_from_center_mm"] = here.mx - here.x.mean()
        s.loc[here.index, "y_from_center_mm"] = here.my - here.y.mean()

        if L - 1 in layers:
            below = layers[L - 1]
            distance, nearest = cKDTree(below[["x", "y"]]).query(points)
            s.loc[here.index, "seconds_since_layer_below"] = now - below.t.to_numpy()[nearest]
            s.loc[here.index, "distance_to_layer_below_mm"] = distance
            counts = cKDTree(below[["x", "y"]]).query_ball_point(points, r=1.5, return_length=True)
            s.loc[here.index, "material_below_count"] = counts

            outline = below[below.is_perimeter == 1]
            if len(outline):
                s.loc[here.index, "distance_to_outline_mm"] = cKDTree(outline[["x", "y"]]).query(points)[0]

        if L - 2 in layers:
            two_below = layers[L - 2]
            _, nearest = cKDTree(two_below[["x", "y"]]).query(points)
            s.loc[here.index, "seconds_since_two_layers_below"] = now - two_below.t.to_numpy()[nearest]

        # Youngest material on the same layer within 1 mm of the measurement point
        # that was printed before now (e.g. the previous infill line).
        same_layer_times = now
        neighbours = cKDTree(here[["x", "y"]]).query_ball_point(points, r=1.0)
        youngest = []
        for i, idx in enumerate(neighbours):
            ages = [now[i] - same_layer_times[j] for j in idx if same_layer_times[j] < now[i] - 0.5]
            youngest.append(min(ages) if ages else NO_MATERIAL_SECONDS)
        s.loc[here.index, "seconds_since_neighbour_same_layer"] = youngest

    for name in ["seconds_since_layer_below", "seconds_since_two_layers_below",
                 "seconds_since_neighbour_same_layer"]:
        s[name] = s[name].clip(0, NO_MATERIAL_SECONDS)
    return s


# ====================================== 3. Map measured rows to the G-code
def find_runs():
    """All run folders that have a merged_data_min_115.csv."""
    return sorted(p.parent for p in DATA_DIR.glob("S*/*/merged_data_min_115.csv"))


def layer_from_z(z):
    """Turn encoder Z into a layer number (0 = first layer).

    Encoder Z has a small constant offset from the G-code Z, so we find where the
    readings cluster within the 0.3 mm layer pitch (a circular mean), snap every
    row to its cluster, and number the clusters from the bottom.
    """
    phase = np.angle(np.mean(np.exp(2j * np.pi * z / LAYER_HEIGHT)))
    cluster_center = phase / (2 * np.pi) * LAYER_HEIGHT
    k = np.round((z - cluster_center) / LAYER_HEIGHT).astype(int)
    return k - k.min()


def refine_offset(measured, tree, toolpath, offset):
    """Repeatedly move the run by the median difference to its nearest toolpath point.
    Returns the refined offset and the median remaining distance (lower = better fit)."""
    for _ in range(10):
        shifted = measured - offset
        _, nearest = tree.query(shifted)
        offset = offset - np.median(toolpath[nearest] - shifted, axis=0)
    distance, _ = tree.query(measured - offset)
    return offset, np.median(distance)


def estimate_xy_offset(rows, samples):
    """Find how far this run is shifted on the bed compared with the G-code.

    The S1-S5 .bgcode files contain one part at Y~20, but the five parts of a plate
    were printed at different Y slots (+0/60/120/180/240 mm) and the order varies.
    1) coarse guess: difference of the medians. On big parts (S6) this can be off by
       several mm, because the camera only measures some travel directions, so a second
       guess snaps it to the nearest slot (a multiple of SLOT_SPACING).
    2) fine: refine both guesses (removes the ~0.5 mm residual) and keep the better fit.
    """
    measured = rows[["X", "Y"]].to_numpy()
    toolpath = samples[["x", "y"]].to_numpy()
    tree = cKDTree(toolpath)
    subset = measured[:: max(1, len(measured) // 5000)]

    median_guess = np.median(measured, axis=0) - np.median(toolpath, axis=0)
    slot_guess = np.round(median_guess / SLOT_SPACING) * SLOT_SPACING
    fits = [refine_offset(subset, tree, toolpath, guess) for guess in (median_guess, slot_guess)]
    offset, _ = min(fits, key=lambda fit: fit[1])
    return offset


def match_rows_to_samples(rows, samples):
    """For every measured row, find the G-code sample the nozzle was at.

    Within the row's layer, take the 8 nearest samples and keep the closest one
    whose print direction agrees with the encoder direction (a perimeter and an
    infill line can pass the same spot). Falls back to the plain nearest sample.
    """
    sample_index = np.full(len(rows), -1)
    distance = np.full(len(rows), np.inf)
    min_cos = np.cos(np.radians(MAX_DIRECTION_ANGLE))

    for L, group in rows.groupby("layer"):
        layer_samples = samples[samples.layer == L]
        if len(layer_samples) == 0:
            continue
        k = min(8, len(layer_samples))
        dist, nearest = cKDTree(layer_samples[["x", "y"]]).query(group[["x_aligned", "y_aligned"]], k=k)
        dist, nearest = dist.reshape(len(group), k), nearest.reshape(len(group), k)

        angle = np.radians(group.angle_deg.to_numpy())[:, None]
        cos_between = (np.cos(angle) * layer_samples.dir_x.to_numpy()[nearest]
                       + np.sin(angle) * layer_samples.dir_y.to_numpy()[nearest])
        moving = ((group.dX != 0) | (group.dY != 0)).to_numpy()[:, None]
        direction_ok = (cos_between >= min_cos) | ~moving

        best = np.where(direction_ok.any(axis=1), direction_ok.argmax(axis=1), 0)
        rows_here = np.flatnonzero(rows.index.isin(group.index))
        sample_index[rows_here] = layer_samples.index.to_numpy()[nearest[np.arange(len(group)), best]]
        distance[rows_here] = dist[np.arange(len(group)), best]

    return sample_index, distance


def load_run(run_dir, samples):
    """Load one measured run and attach the G-code features of its matched samples."""
    name = run_dir.name
    shape, part = name[:2], name.split("_")[-1]
    rows = pd.read_csv(run_dir / "merged_data_min_115.csv").reset_index(drop=True)

    rows["layer"] = layer_from_z(rows.Z.to_numpy())
    offset = estimate_xy_offset(rows, samples)
    rows["x_aligned"] = rows.X - offset[0]
    rows["y_aligned"] = rows.Y - offset[1]
    sample_index, distance = match_rows_to_samples(rows, samples)

    rows["match_distance_mm"] = distance
    matched = rows[distance <= MAX_MATCH_DISTANCE].copy()
    matched_samples = samples.loc[sample_index[distance <= MAX_MATCH_DISTANCE]].reset_index(drop=True)
    matched = matched.reset_index(drop=True)
    matched[FEATURES] = matched_samples[FEATURES]
    matched["gx"], matched["gy"], matched["gz"] = matched_samples.x, matched_samples.y, matched_samples.z
    matched["run"], matched["specimen"], matched["part"] = name, shape, part

    report = dict(run=name, specimen=shape, part=part, rows=len(rows), rows_matched=len(matched),
                  fraction_matched=round(len(matched) / len(rows), 4),
                  x_offset_mm=round(offset[0], 3), y_offset_mm=round(offset[1], 3),
                  median_distance_mm=round(float(np.median(distance[np.isfinite(distance)])), 3),
                  layers_in_data=int(rows.layer.max()) + 1, layers_in_gcode=int(samples.layer.max()) + 1)
    return matched, report


def build_dataset():
    samples_per_shape = {}
    for shape in SHAPES:
        path = find_bgcode(shape)
        samples = gcode_features(moves_to_samples(parse_gcode(path)))
        layer_seconds = samples.groupby("layer").t.agg(lambda t: t.max() - t.min()).median()
        print(f"{shape}: {path.name} -> {len(samples)} samples, "
              f"{samples.layer.nunique()} layers, median layer time {layer_seconds:.1f} s")
        samples_per_shape[shape] = samples

    runs, reports = [], []
    for run_dir in find_runs():
        matched, report = load_run(run_dir, samples_per_shape[run_dir.name[:2]])
        print(f"  {report['run']:<28} offset ({report['x_offset_mm']:7.2f}, {report['y_offset_mm']:7.2f}) mm"
              f"  matched {report['fraction_matched']:.1%}  median dist {report['median_distance_mm']} mm"
              f"  layers {report['layers_in_data']}/{report['layers_in_gcode']}")
        runs.append(matched)
        reports.append(report)

    df = pd.concat(runs, ignore_index=True)
    df = df[df.Z >= MIN_Z].reset_index(drop=True)
    return df, pd.DataFrame(reports)


# ================================================================ 4. Models
# Every fit function gets (X_train, y_train, X_val, y_val) and returns
# (predict_function, info). The validation set is only used to pick settings.

def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def fit_mean(X_train, y_train, X_val, y_val):
    model = DummyRegressor().fit(X_train, y_train)
    return model.predict, {}


def fit_decision_tree(X_train, y_train, X_val, y_val):
    """Pick the leaf size that does best on the validation prints."""
    best = None
    for leaf in [20, 100, 500, 2000]:
        model = DecisionTreeRegressor(min_samples_leaf=leaf, random_state=SEED).fit(X_train, y_train)
        score = mae(y_val, model.predict(X_val))
        if best is None or score < best[0]:
            best = (score, leaf, model)
    return best[2].predict, {"min_samples_leaf": best[1]}


def fit_random_forest(X_train, y_train, X_val, y_val):
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5,
                                  n_jobs=-1, random_state=SEED).fit(X_train, y_train)
    return model.predict, {}


def fit_gradient_boosting(X_train, y_train, X_val, y_val):
    """Boost up to 600 trees, then refit with the number that was best on validation."""
    settings = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                    l2_regularization=1.0, early_stopping=False, random_state=SEED)
    model = HistGradientBoostingRegressor(max_iter=600, **settings).fit(X_train, y_train)
    val_mae = [mae(y_val, p) for p in model.staged_predict(X_val)]
    best_iter = int(np.argmin(val_mae)) + 1
    model = HistGradientBoostingRegressor(max_iter=best_iter, **settings).fit(X_train, y_train)
    return model.predict, {"trees": best_iter}


class MLP(torch.nn.Module):
    """3 hidden layers of 128 units."""

    def __init__(self, n_inputs):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, 128), torch.nn.SiLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(X_train, y_train, X_val, y_val, epochs=60, patience=8):
    """Small neural network. Inputs and target are standardised; stops when validation stops improving."""
    torch.manual_seed(SEED)
    x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-6
    y_mean, y_std = y_train.mean(), y_train.std()

    def to_tensor(X):
        return torch.tensor((X - x_mean) / x_std, dtype=torch.float32)

    xt, yt = to_tensor(X_train), torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    xv = to_tensor(X_val)
    model = MLP(X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = torch.nn.HuberLoss(delta=0.5)

    history, best_state, best_val, bad_epochs = [], None, np.inf, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(xt))
        for start in range(0, len(xt), 2048):
            batch = order[start:start + 2048]
            optimizer.zero_grad()
            loss = loss_fn(model(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_mae = mae(y_train, model(xt).numpy() * y_std + y_mean)
            val_mae = mae(y_val, model(xv).numpy() * y_std + y_mean)
        history.append(dict(epoch=epoch + 1, train_mae=train_mae, val_mae=val_mae))
        if val_mae < best_val:
            best_val, best_state, bad_epochs = val_mae, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return model(to_tensor(X)).numpy() * y_std + y_mean

    return predict, {"epochs": len(history), "history": history}


MODELS = {
    "mean": fit_mean,
    "decision_tree": fit_decision_tree,
    "random_forest": fit_random_forest,
    "gradient_boosting": fit_gradient_boosting,
    "mlp": fit_mlp,
}


# ======================================================== 5. SHAP values
def shap_values(predict, X_train, X_test):
    """SHAP values for a random subset of test rows.

    A SHAP value says how many degC one feature pushed one prediction above or
    below the model's average prediction (average over the background rows).
    Tree models use the fast exact TreeExplainer; the MLP uses the slower
    permutation explainer, which only needs the predict function.
    """
    rng = np.random.default_rng(SEED)
    rows = rng.choice(len(X_test), min(SHAP_ROWS, len(X_test)), replace=False)
    background = X_train[rng.choice(len(X_train), SHAP_BACKGROUND_ROWS, replace=False)]
    model = getattr(predict, "__self__", None)  # the sklearn model behind `model.predict`
    if isinstance(model, (DecisionTreeRegressor, RandomForestRegressor, HistGradientBoostingRegressor)):
        explainer = shap.TreeExplainer(model, background)
        return rows, explainer.shap_values(X_test[rows], check_additivity=False)
    explainer = shap.PermutationExplainer(predict, background, seed=SEED)
    return rows, explainer(X_test[rows], silent=True).values


def shap_table(split, fold, model, test, rows, values):
    """One row per explained test row: the feature values and their SHAP values."""
    table = test.iloc[rows][["run"] + FEATURES].reset_index(drop=True)
    table[[f"shap_{f}" for f in FEATURES]] = values
    table.insert(0, "model", model)
    table.insert(0, "fold", fold)
    table.insert(0, "split", split)
    return table


# ===================================================== 6. Splits and saving
def splits(df):
    """Yield the established evaluations plus one external P6 evaluation."""
    train_parts, val_part = ["P1", "P2", "P3"], "P4"
    core = df[df.specimen.isin(TRAINING_SHAPES)]
    yield ("A_unseen_print", "P5",
           core[core.part.isin(train_parts)], core[core.part == val_part], core[core.part == "P5"])
    for shape in SHAPES:
        if shape not in TRAINING_SHAPES:
            continue
        others = core[core.specimen != shape]
        yield ("B_unseen_shape", shape,
               others[others.part.isin(train_parts)], others[others.part == val_part], core[core.specimen == shape])
    # External P6 check: fit only on the established P1-P3/P4 training setup.
    # S6/P1 labels are used for scoring and display only, never for fitting.
    yield ("P6_external", "P6",
           core[core.part.isin(train_parts)],
           core[core.part == val_part],
           df[df.specimen == "S6"])


def rows_per_print(df, n):
    """Take the same number of rows from every print."""
    return df.groupby("run", group_keys=False).apply(lambda g: g.sample(min(len(g), n), random_state=SEED))


def metrics(test, prediction):
    y = test.p_temp.to_numpy()
    error = prediction - y
    per_print = {run: float(np.abs(error[idx]).mean()) for run, idx in test.groupby("run").indices.items()}
    return dict(MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error ** 2))),
                R2=float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)), bias=float(error.mean()),
                per_print_MAE=per_print)


def save_csv_per_shape(predictions):
    """Write core shapes to predictions/csv and external checks separately."""
    csv_dir = OUT_DIR / "csv"
    csv_dir.mkdir(exist_ok=True)
    for shape, rows in predictions.groupby("specimen"):
        if rows.split.eq("P6_external").all():
            external_dir = csv_dir / "external"
            external_dir.mkdir(exist_ok=True)
            rows.to_csv(external_dir / f"P6_{shape}.csv", index=False)
        else:
            rows.to_csv(csv_dir / f"{shape}.csv", index=False)


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print("1-3. Reading G-code and matching measured rows ...")
    df, mapping_report = build_dataset()
    mapping_report.to_csv(OUT_DIR / "mapping_report.csv", index=False)
    print(f"Dataset: {len(df)} rows from {df.run.nunique()} prints (Z >= {MIN_Z} mm)\n")

    print("4-6. Training, explaining and testing ...")
    all_predictions, all_metrics, mlp_history, all_shap = [], {}, [], []
    for split, fold, train, val, test in splits(df):
        train = rows_per_print(train, TRAIN_ROWS_PER_PRINT)
        val = rows_per_print(val, VAL_ROWS_PER_PRINT)
        X_train, y_train = train[FEATURES].to_numpy(float), train.p_temp.to_numpy()
        X_val, y_val = val[FEATURES].to_numpy(float), val.p_temp.to_numpy()
        X_test = test[FEATURES].to_numpy(float)

        result = test[["run", "specimen", "part", "timestamp", "X", "Y", "Z",
                       "gx", "gy", "gz", "layer", "p_temp"]].copy()
        result.insert(0, "fold", fold)
        result.insert(0, "split", split)
        all_metrics.setdefault(split, {})[fold] = {}

        for name, fit in MODELS.items():
            start = time.time()
            predict, info = fit(X_train, y_train, X_val, y_val)
            end = time.time()
            result[f"pred_{name}"] = predict(X_test)
            print(f"{name} used {end - start}s")
            scores = metrics(test, result[f"pred_{name}"].to_numpy())
            scores["settings"] = {k: v for k, v in info.items() if k != "history"}
            all_metrics[split][fold][name] = scores
            for h in info.get("history", []):
                mlp_history.append(dict(split=split, fold=fold, **h))
            if name != "mean":  # the mean baseline ignores every feature
                rows, values = shap_values(predict, X_train, X_test)
                all_shap.append(shap_table(split, fold, name, test, rows, values))
            print(f"  {split:<15} {fold:<3} {name:<18} MAE {scores['MAE']:6.2f}  "
                  f"RMSE {scores['RMSE']:6.2f}  R2 {scores['R2']:6.3f}")
        all_predictions.append(result)

    # Average the unseen-shape folds into one number per model.
    folds = all_metrics["B_unseen_shape"]
    all_metrics["B_unseen_shape_mean"] = {
        name: {m: float(np.mean([folds[f][name][m] for f in folds])) for m in ["MAE", "RMSE", "R2", "bias"]}
        for name in MODELS}

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_parquet(OUT_DIR / "predictions.parquet", index=False)
    save_csv_per_shape(predictions)
    pd.DataFrame(mlp_history).to_csv(OUT_DIR / "mlp_history.csv", index=False)
    pd.concat(all_shap, ignore_index=True).to_parquet(OUT_DIR / "shap_values.parquet", index=False)
    (OUT_DIR / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    (OUT_DIR / "features.json").write_text(json.dumps(FEATURES, indent=2))

    print("\nSummary (MAE in degC)")
    print(f"  {'model':<18} {'A unseen print':>15} {'B unseen shape':>15}")
    for name in MODELS:
        print(f"  {name:<18} {all_metrics['A_unseen_print']['P5'][name]['MAE']:15.2f} "
              f"{all_metrics['B_unseen_shape_mean'][name]['MAE']:15.2f}")
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
