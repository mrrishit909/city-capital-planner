"""failure-model and risk-engine: five-year failure probability for every asset, the age-only baseline it has to beat,
and the evidence shown beside a score.

One gradient-boosted model across asset classes (the class is a feature). Training looks at the world as it stood on
1 January 2021: features from 2016-2020, label = "failed at least once in 2021-2025". Scoring today uses 2021-2025 the same way.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import world

VERSION = "failure-gbm-1.0.0"
FEATURES = ["asset_class", "age_years", "age_vs_material_life", "material", "diameter_mm", "soil_corrosivity", "flood_zone", "traffic", "criticality", "length_m",
            "failures_last_5y", "nearby_failures_last_5y", "last_condition_score"]
LABELS = {"age_years": "age", "age_vs_material_life": "age against the material's expected life", "material": "material", "soil_corrosivity": "soil corrosivity", "flood_zone": "flood zone", "traffic": "traffic load",
          "failures_last_5y": "its own failures in the last five years", "nearby_failures_last_5y": "failures within about 225 m in the last five years", "last_condition_score": "last inspection score",
          "diameter_mm": "diameter", "criticality": "criticality", "length_m": "length", "asset_class": "asset class"}
MATERIALS = sorted({m[0] for c in world.CLASSES.values() for m in c[3]})
CELL = 150.0


def nearby(a, window):
    """Failures in the window on other assets within the 3x3 block of 150 m cells around each asset."""
    g = int(world.SIZE_M // CELL) + 2
    ix, iy = (a["x"] // CELL).astype(int) + 1, (a["y"] // CELL).astype(int) + 1
    own = a["fails"][window].sum(0)
    grid = np.zeros((g + 1, g + 1))
    np.add.at(grid, (ix, iy), own)
    block = sum(np.roll(np.roll(grid, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return block[ix, iy] - own


def features(a, year, condition=None):
    """Feature matrix as of 1 January `year`. `condition`: latest inspection score per asset (NaN if never inspected); derived from the world if omitted."""
    t = year - world.YEARS[0]
    window = slice(max(0, t - 5), t)
    if condition is None:
        yr, idx, score = a["inspections"]
        condition = np.full(a["n"], np.nan)
        keep = yr < year
        order = np.argsort(yr[keep], kind="stable")
        condition[idx[keep][order]] = score[keep][order]                    # later inspections overwrite earlier ones
    age = np.maximum(0, year - a["installed"]).astype(float)
    mat = np.array([MATERIALS.index(m) for m in a["material"]], dtype=float)
    return np.column_stack([a["cls"], age, age / a["life"], mat, a["diameter"], a["soil"], a["flood"], a["traffic"], a["criticality"], a["length"],
                            a["fails"][window].sum(0), nearby(a, window), condition])


class AgeOnly:
    """Baseline: failure rate by age-against-life decile, per asset class. This is roughly what an age-based replacement policy assumes."""

    def fit(self, X, y):
        self.tables = {}
        for c in np.unique(X[:, 0]):
            m = X[:, 0] == c
            edges = np.quantile(X[m, 2], np.linspace(0, 1, 11)[1:-1])
            b = np.searchsorted(edges, X[m, 2])
            self.tables[c] = (edges, np.array([y[m][b == k].mean() if (b == k).any() else y[m].mean() for k in range(10)]))
        return self

    def predict_proba(self, X):
        p = np.zeros(len(X))
        for c, (edges, rates) in self.tables.items():
            m = X[:, 0] == c
            p[m] = rates[np.searchsorted(edges, X[m, 2])]
        return np.column_stack([1 - p, p])


def fit(X, y):
    return HistGradientBoostingClassifier(max_iter=220, learning_rate=0.06, max_leaf_nodes=24, l2_regularization=1.0, categorical_features=[0, 3], random_state=0).fit(X, y)


def scores(y, p):
    order = np.argsort(-p)
    top = order[: max(1, len(y) // 20)]
    return {"auc": round(float(roc_auc_score(y, p)), 4), "average_precision": round(float(average_precision_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 5),
            "share_of_failures_in_top_5pct": round(float(y[top].sum() / max(1, y.sum())), 4), "failure_rate_in_top_5pct": round(float(y[top].mean()), 4), "base_rate": round(float(y.mean()), 4)}


def train(a, holdout=0.25):
    """-> (production model fitted on every asset, age-only baseline, metrics on a held-out quarter of assets)."""
    X, y = features(a, 2021), a["fails"][5:10].any(0)
    exists = a["installed"] < 2021
    X, y = X[exists], y[exists]
    rng = np.random.default_rng(1)
    test = rng.random(len(y)) < holdout
    m, b = fit(X[~test], y[~test]), AgeOnly().fit(X[~test], y[~test])
    pm, pb = m.predict_proba(X[test])[:, 1], b.predict_proba(X[test])[:, 1]
    metrics = {"model": scores(y[test], pm), "baseline": scores(y[test], pb), "train_assets": int((~test).sum()), "test_assets": int(test.sum()),
               "by_class": {world.NAMES[c]: {"model_auc": round(float(roc_auc_score(y[test][X[test][:, 0] == c], pm[X[test][:, 0] == c])), 3), "age_only_auc": round(float(roc_auc_score(y[test][X[test][:, 0] == c], pb[X[test][:, 0] == c])), 3)}
                            for c in range(len(world.NAMES))},
               "calibration": [{"predicted": round(float(pm[q].mean()), 4), "observed": round(float(y[test][q].mean()), 4), "assets": int(q.sum())}
                               for q in (lambda e: [(pm >= lo) & (pm < hi) for lo, hi in zip(e[:-1], e[1:])])(np.array([0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01])) if q.any()]}
    return fit(X, y), AgeOnly().fit(X, y), metrics


def explain(model, X, row, typical):
    """One-at-a-time evidence: how the probability changes if each feature is set to what is typical for the asset's class.
    Not a causal claim and not additive; it answers "which facts about this asset is the model leaning on"."""
    p = float(model.predict_proba(row[None])[0, 1])
    out = []
    for j, name in enumerate(FEATURES):
        if name == "asset_class" or (np.isnan(row[j]) and np.isnan(typical[j])) or row[j] == typical[j]:
            continue
        alt = row.copy()
        alt[j] = typical[j]
        out.append({"feature": name, "label": LABELS[name], "value": None if np.isnan(row[j]) else round(float(row[j]), 3), "typical": None if np.isnan(typical[j]) else round(float(typical[j]), 3),
                    "effect": round(p - float(model.predict_proba(alt[None])[0, 1]), 4)})
    return p, sorted(out, key=lambda e: -abs(e["effect"]))


def typical(X):
    """Per-class medians (mode for material), the comparison point for explanations."""
    out = {}
    for c in np.unique(X[:, 0]):
        m = X[X[:, 0] == c]
        t = np.nanmedian(m, axis=0)
        vals, counts = np.unique(m[:, 3], return_counts=True)
        t[3] = vals[counts.argmax()]
        out[int(c)] = t
    return out


def rate_by_age(a, cls=0):
    """Observed annual failures per 100 assets, by age band and material, over the ten years of history."""
    out = {}
    m = a["cls"] == cls
    for mat in sorted(set(a["material"][m])):
        mm = m & (a["material"] == mat)
        rows = []
        for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 200)):
            events = years = 0
            for t, yr in enumerate(world.YEARS):
                age = yr - a["installed"]
                sel = mm & (age >= lo) & (age < hi) & (age >= 0)
                events, years = events + int(a["fails"][t, sel].sum()), years + int(sel.sum())
            if years >= 300:
                rows.append({"age": f"{lo}-{hi}" if hi < 200 else f"{lo}+", "per_100_per_year": round(100 * events / years, 2), "asset_years": years})
        out[mat] = rows
    return out


def annual_rate(p5):
    """Five-year probability -> expected failures per year (a failed asset is repaired, not replaced, so it can fail again)."""
    return -np.log(1 - np.clip(p5, 0, 0.999)) / 5
