"""Unit tests for the synthetic city, the failure model, complaint clustering and the capital planner."""
import numpy as np
import pytest

from cc import complaints, model, planner, world

H = len(world.YEARS)


@pytest.fixture(scope="module")
def town():
    return world.build(11, 3000)


@pytest.fixture(scope="module")
def city():
    return world.build(10, 100_000)


@pytest.fixture(scope="module")
def fitted(city):
    gbm, age, metrics = model.train(city)
    X = model.features(city, 2026)
    return gbm, age, metrics, X, gbm.predict_proba(X)[:, 1]


def project(key, cost, loss, cls="storm_drain", block=(0, 0), equity=False, treatment="replacement", group=None, cond=50.0, eff=1.0):
    return {"key": key, "group": group or key, "asset_class": cls, "treatment": treatment, "project_type": f"{cls}_{treatment}", "name": key, "assets": [0], "district": 0, "equity": equity, "block": block, "cost": cost,
            "effectiveness": eff, "annual_failures": loss / 1000, "annual_repair": loss / 2, "annual_loss": loss, "mean_condition": cond, "mean_probability": 0.3}


def test_world_is_deterministic_and_fills_its_four_tiles(town):
    world.build.cache_clear()
    again = world.build(11, 3000)
    assert (again["fails"] == town["fails"]).all() and (again["x"] == town["x"]).all() and again["fails"].shape == (H + world.FUTURE, 3000)
    lon, lat = world.to_lonlat(town["x"], town["y"])
    assert world.WEST <= lon.min() and lon.max() <= world.EAST and world.SOUTH <= lat.min() and lat.max() <= world.NORTH
    w, s, e, n = world.tile_bounds(12, 930, 1560)
    assert w == world.WEST and n == world.NORTH and abs(world.M_PER_DEG_LON * (world.EAST - world.WEST) - 15142) < 5
    x, y = world.metres(*world.to_lonlat(1234.0, 5678.0))
    assert abs(x - 1234) < 1e-6 and abs(y - 5678) < 1e-6
    assert not town["fails"][:, town["installed"] > 2030].any() and not (town["fails"][0] & (town["installed"] > 2016)).any()      # nothing fails before it exists


def test_features_use_only_the_past(city):
    """Changing what happens from 2021 on must not move a single feature of the 2021 snapshot."""
    X = model.features(city, 2021)
    altered = {**city, "fails": city["fails"].copy()}
    altered["fails"][5:] = ~altered["fails"][5:]
    yr, idx, score = city["inspections"]
    altered["inspections"] = (yr, idx, np.where(yr >= 2021, 1.0, score))
    X2 = model.features(altered, 2021)
    assert np.array_equal(X, X2, equal_nan=True)
    assert X.shape[1] == len(model.FEATURES) and (X[:, model.FEATURES.index("failures_last_5y")] == city["fails"][0:5].sum(0)).all()


def test_nearby_counts_neighbours_not_self(town):
    a = {**town, "fails": np.zeros_like(town["fails"])}
    a["fails"][0, 7] = True
    near = model.nearby(a, slice(0, 5))
    close = (np.abs(town["x"] - town["x"][7]) < 150) & (np.abs(town["y"] - town["y"][7]) < 150)
    assert near[7] == 0 and near[close & (np.arange(3000) != 7)].min(initial=1) == 1 and near[np.hypot(town["x"] - town["x"][7], town["y"] - town["y"][7]) > 500].sum() == 0


def test_model_beats_age_alone_on_held_out_assets_and_on_the_future(city, fitted):
    gbm, age, metrics, X, p = fitted
    assert metrics["model"]["auc"] > metrics["baseline"]["auc"] + 0.03 and metrics["model"]["brier"] < metrics["baseline"]["brier"]
    assert all(abs(c["predicted"] - c["observed"]) < 0.05 for c in metrics["calibration"])
    future = city["fails"][H:].any(0)                                        # five years no model or feature has seen
    m, b = model.scores(future, p), model.scores(future, age.predict_proba(X)[:, 1])
    assert m["auc"] > b["auc"] + 0.03 and m["failure_rate_in_top_5pct"] > b["failure_rate_in_top_5pct"]
    assert abs(model.annual_rate(p).sum() - city["fails"][H:].sum() / 5) / (city["fails"][H:].sum() / 5) < 0.1      # expected failures a year within 10% of what the simulator then produced


def test_explanation_names_the_facts_that_differ(fitted):
    gbm, _, _, X, p = fitted
    i = int(np.argmax(p * (X[:, 0] == 0)))
    typ = model.typical(X)[0]
    prob, ev = model.explain(gbm, None, X[i], typ)
    assert abs(prob - p[i]) < 1e-9 and ev[0]["effect"] > 0.05 and [abs(e["effect"]) for e in ev] == sorted((abs(e["effect"]) for e in ev), reverse=True)
    assert model.explain(gbm, None, typ.copy(), typ)[1] == []               # an entirely typical asset has nothing to explain


def test_rate_by_age_rises_for_cast_iron(city):
    rows = model.rate_by_age(city, 0)["cast_iron"]
    assert [r["per_100_per_year"] for r in rows] == sorted(r["per_100_per_year"] for r in rows) and all(r["asset_years"] >= 300 for r in rows)


def test_complaint_topics_and_clusters():
    assert complaints.classify("Water bubbling up through the pavement") == "water_leak" and complaints.classify("pothole damaged my tire") == "pothole" and complaints.classify("graffiti on the underpass") == "other"
    for topic, phrases in world.COMPLAINTS.items():
        assert all(complaints.classify(p) == topic for p in phrases), topic
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(1000, 30, 12), rng.uniform(0, 15000, 40)])
    y = np.concatenate([rng.normal(2000, 30, 12), rng.uniform(0, 15000, 40)])
    labels = complaints.cluster(x, y)
    assert len(set(labels[:12])) == 1 and labels[0] != -1 and (labels[12:] == -1).all() and (complaints.cluster(x[:3], y[:3]) == -1).all()


def test_plan_respects_budgets_alternatives_and_equity():
    ps = [project("a", 60_000, 30_000, equity=False), project("b", 50_000, 20_000, equity=True), project("c", 50_000, 19_000, equity=True), project("d-replace", 90_000, 40_000, group="d"),
          project("d-reline", 40_000, 40_000, group="d", treatment="relining", eff=0.6)]
    free = planner.optimize(ps, [100_000, 100_000], 0.0, True, 5)
    o = planner.outcomes(ps, free["selection"], [100_000, 100_000])
    assert free["status"] == "OPTIMAL" and all(s <= 100_000 for s in o["spend_by_year"]) and not {3, 4} <= set(free["selection"])
    fair = planner.optimize(ps, [100_000, 100_000], 0.6, True, 5)
    of = planner.outcomes(ps, fair["selection"], [100_000, 100_000])
    assert of["equity_share_of_spend"] >= 0.6 and of["expected_loss_avoided"] <= o["expected_loss_avoided"]
    assert planner.optimize(ps, [10_000], 0.0, True, 5)["selection"] == {}


def test_dig_once_and_shared_trench():
    road, main = project("road", 100_000, 30_000, cls="road_segment", block=(3, 3), treatment="resurfacing"), project("main", 100_000, 29_000, cls="water_main", block=(3, 3))
    assert planner.dig_once_pairs([road, main]) == [(0, 1)]
    tight = planner.optimize([road, main], [100_000, 100_000], 0.0, True, 5)["selection"]
    assert tight[1] <= tight[0]                                              # the main is never laid after the road is resurfaced
    assert planner.outcomes([road, main], {0: 1, 1: 2}, [100_000] * 2)["dig_once_conflicts"] == 1
    both = planner.optimize([road, main], [170_000, 0.001], 0.0, True, 5)["selection"]      # 200k of work fits in 170k only because the trench is shared
    o = planner.outcomes([road, main], both, [170_000, 0.001])
    assert both == {0: 1, 1: 1} and o["shared_trench_saving"] == 30_000 and o["total_spend"] == 170_000
    assert len(planner.optimize([road, main], [170_000, 0.001], 0.0, False, 5)["selection"]) == 1


def test_optimizer_is_never_worse_than_the_baselines_it_is_compared_with(city, fitted):
    _, _, _, X, p = fitted
    ps = planner.candidates(city, p, X[:, 12])
    assert len(ps) > 3000 and all(q["cost"] > 0 and q["annual_loss"] > 0 and len(q["assets"]) >= 1 for q in ps) and len({q["key"] for q in ps}) == len(ps)
    budgets = [30e6] * 5
    opt, wf, rg = (planner.outcomes(ps, r["selection"], budgets) for r in (planner.optimize(ps, budgets, 0.35, True, 20), planner.worst_first(ps, budgets), planner.ratio_greedy(ps, budgets)))
    assert all(s <= 30e6 for o in (opt, wf, rg) for s in o["spend_by_year"])
    assert opt["expected_loss_avoided"] > 2 * wf["expected_loss_avoided"] and opt["expected_loss_avoided"] >= rg["expected_loss_avoided"] and opt["dig_once_conflicts"] == 0 and opt["equity_share_of_spend"] >= 0.35
