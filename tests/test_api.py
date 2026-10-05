"""Integration, end-to-end and security tests against a real Postgres (the seed loads a 100,000-asset city; about 20 s)."""
import numpy as np
import pytest

from core import db, jobs, scenario
from cc import world

from .conftest import bearer

PLANNER, VIEWER, ADMIN, OTHER = bearer("acme", "planner"), bearer("acme", "viewer"), bearer("acme", "admin"), bearer("other", "planner")


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def feature(ext, lon=-98.17, lat=39.30, **props):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + 0.001, lat]]},
            "properties": {"external_id": ext, "asset_class": "water_main", "material": "cast_iron", "installed_year": 1931, "diameter_mm": 300, **props}}


def test_demo_journey(demo, seeded):
    a = seeded["acme"]["world"]
    s = demo["sum"]
    assert s["assets"] == 100_000 and s["model"]["held_out"]["auc"] > s["model"]["age_only_baseline"]["auc"]
    future = a["fails"][len(world.YEARS):].sum() / 5                         # what the simulator went on to produce; never loaded into the database
    assert abs(s["expected_failures_per_year"] - future) / future < 0.1
    cells = [c for i in range(4) for c in demo[f"t{i}"]["cells"]]
    assert sum(c[3] for c in cells) == 100_000 and abs(sum(c[2] for c in cells) - s["expected_loss_5y"]) < 0.001 * s["expected_loss_5y"]      # the four tiles are the whole city, once
    top, r = demo["top"]["items"][0], demo["risk"]
    assert r["rank_in_class_by_expected_loss"] == 1 and r["failure_probability"] > 5 * r["class_median_probability"] and r["failure_probability"] > 2 * r["age_only_probability"]
    assert abs(r["expected_loss"] - r["failure_probability"] * r["consequence"]["total"]) < 1 and r["evidence"][0]["effect"] > 0.05 and len(r["failures"]) >= 2
    i = int(top["external_id"].split("-")[1])
    assert a["fails"][:10, i].sum() == len(r["failures"]) and a["material"][i] == top["material"]
    n = demo["near"]
    close = np.hypot(a["x"] - a["x"][i], a["y"] - a["y"][i]) <= 400
    assert n["failures_10y"] == int(a["fails"][:10, close].sum()) and n["failures_per_asset_here"] > 2 * n["failures_per_asset_citywide"]
    assert n["complaint_clusters"] and n["complaint_clusters"][0]["category"] == "water_leak" and demo["clus"]["items"][0]["last_30_days"] >= demo["clus"]["items"][-1]["last_30_days"]
    b = demo["back"]
    assert b["budget_share_of_backlog"] < 0.2 and b["candidate_projects"] == demo["plan"]["result"]["candidates"]
    o = demo["out"]
    opt, wf, rg = o["optimized"], o["worst_first"], o["ratio_greedy"]
    assert o["solver"]["status"] in ("OPTIMAL", "FEASIBLE") and all(x <= 30_000_000 for x in opt["spend_by_year"]) and opt["equity_share_of_spend"] >= 0.35 and opt["dig_once_conflicts"] == 0
    assert opt["risk_reduction_per_dollar"] > 2 * wf["risk_reduction_per_dollar"] and opt["expected_loss_avoided"] >= rg["expected_loss_avoided"] and len(o["project_points"]) == opt["projects"]
    c = demo["cut"]
    k = c["compared_to"]
    assert c["optimized"]["budget"] == 120_000_000 and k["budget_change"] == -0.2 and k["additional_expected_failures"] > 0 and k["additional_expected_loss"] > 0 and k["projects_dropped"] > 0
    assert 0 < -k["expected_loss_avoided_change_share"] < 0.2               # the cut removes the least valuable work, so less than 20% of the benefit
    assert demo["audit"]["chain_valid"] and [e["action"] for e in demo["audit"]["events"]].count("plan.optimized") == 2


def test_a_good_inspection_lowers_the_risk_and_a_bad_one_raises_it(client, demo):
    aid = demo["top"]["items"][1]["id"]
    before = client.get(f"/v1/assets/{aid}/risk", headers=VIEWER).json()["failure_probability"]
    good = client.post("/v1/inspections", headers=PLANNER, json={"asset_id": aid, "condition_score": 95, "observations": {"note": "relined last year"}}).json()
    assert good["failure_probability"]["before"] == before and good["failure_probability"]["after"] < before
    again = client.get(f"/v1/assets/{aid}/risk", headers=VIEWER).json()
    assert again["failure_probability"] == good["failure_probability"]["after"] and again["inspections"][0]["condition_score"] == 95
    bad = client.post("/v1/inspections", headers=PLANNER, json={"asset_id": aid, "condition_score": 5}).json()
    assert bad["failure_probability"]["after"] > good["failure_probability"]["after"]
    assert client.post("/v1/inspections", headers=PLANNER, json={"asset_id": aid, "condition_score": 140}).status_code == 422
    events = client.get("/v1/audit?limit=3", headers=ADMIN).json()["events"]
    assert events[0]["action"] == "inspection.recorded" and events[0]["detail"]["probability_after"] == bad["failure_probability"]["after"]


def test_import_scores_on_arrival_and_reimport_updates_in_place(client, demo):
    body = {"type": "FeatureCollection", "features": [feature("NEW-1"), feature("NEW-2", material="pvc", installed_year=2020)]}
    first = client.post("/v1/assets:import", headers=PLANNER, json=body).json()
    assert first["created"] == 2 and first["updated"] == 0
    old, new = first["items"]
    assert old["failure_probability"] > new["failure_probability"]           # a 1931 cast-iron main against a 2020 PVC one
    second = client.post("/v1/assets:import", headers=PLANNER, json=body).json()
    assert second["created"] == 0 and second["updated"] == 2 and second["items"][0]["id"] == old["id"]
    assert client.get("/v1/risk/summary", headers=VIEWER).json()["assets"] == 100_002
    got = client.get(f"/v1/assets/{old['id']}/risk", headers=VIEWER).json()
    assert got["asset"]["external_id"] == "NEW-1" and got["failure_probability"] == old["failure_probability"] and got["inspections"] == [] and got["age_only_probability"] != got["failure_probability"]


@pytest.mark.parametrize("body,code", [
    ({"type": "FeatureCollection", "features": [feature("BAD-1", material="unobtainium")]}, "invalid_feature"),
    ({"type": "FeatureCollection", "features": [feature("BAD-2", installed_year=1200)]}, "invalid_feature"),
    ({"type": "FeatureCollection", "features": [feature("BAD-3", lon=-90.0)]}, "outside_service_area"),
    ({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": "DROP TABLE"}, "properties": feature("BAD-4")["properties"]}]}, "invalid_feature"),
])
def test_malformed_imports_are_refused_whole(client, demo, body, code):
    body["features"].insert(0, feature("GOOD-BEFORE-BAD"))
    res = client.post("/v1/assets:import", headers=PLANNER, json=body)
    assert res.status_code == 422 and res.json()["code"] == code
    with db.tx() as c:
        assert c.execute("SELECT count(*) AS n FROM infrastructure_assets WHERE external_id = 'GOOD-BEFORE-BAD'").fetchone()["n"] == 0      # all or nothing


def test_validation(client, demo):
    assert client.get("/v1/map/tiles/12/930/999999", headers=VIEWER).status_code == 422 and client.get("/v1/map/tiles/3/1/1", headers=VIEWER).status_code == 422
    assert client.get("/v1/map/tiles/12/100/100", headers=VIEWER).json()["cells"] == []      # a tile somewhere else on Earth is simply empty
    close = client.get("/v1/map/tiles/16/14896/24974", headers=VIEWER).json()
    assert close["kind"] == "assets" and all(f["geometry"]["type"] in ("Point", "LineString") for f in close["features"])
    assert client.get("/v1/assets?order=expected_loss;DROP TABLE failures", headers=VIEWER).status_code == 422
    assert client.get("/v1/assets?asset_class=water_main' OR '1'='1", headers=VIEWER).json()["count"] == 0
    assert client.post("/v1/plans:optimize", headers=PLANNER, json={"name": "x" * 3, "annual_budgets": [-5]}).status_code == 422
    assert client.post("/v1/plans:optimize", headers=PLANNER, json={"name": "too long", "annual_budgets": [1] * 11}).status_code == 422
    assert client.get("/v1/projects/summary?annual_budget=0", headers=VIEWER).status_code == 422


def test_plan_request_is_idempotent_with_a_key(client, demo):
    h = {**PLANNER, "Idempotency-Key": "plan-once"}
    body = {"name": "Small plan", "annual_budgets": [5_000_000, 5_000_000], "constraints": {"equity_min_share": 0.5, "dig_once": True}, "time_limit_seconds": 10}
    a, b = client.post("/v1/plans:optimize", headers=h, json=body).json(), client.post("/v1/plans:optimize", headers=h, json=body).json()
    assert a["job_id"] == b["job_id"]
    jobs.drain()
    plan = client.get(a["status_url"], headers=PLANNER).json()["result"]["plan_id"]
    out = client.get(f"/v1/plans/{plan}/outcomes", headers=VIEWER).json()["optimized"]
    assert len(out["spend_by_year"]) == 2 and all(s <= 5_000_000 for s in out["spend_by_year"]) and out["equity_share_of_spend"] >= 0.5
    with db.tx() as c:
        assert c.execute("SELECT count(*) AS n FROM planning_scenarios WHERE name = 'Small plan'").fetchone()["n"] == 1


@pytest.mark.parametrize("headers,method,path,body,expected", [
    ({}, "GET", "/v1/risk/summary", None, 401),
    (VIEWER, "POST", "/v1/assets:import", {}, 403),
    (VIEWER, "POST", "/v1/inspections", {}, 403),
    (VIEWER, "POST", "/v1/plans:optimize", {}, 403),
    (VIEWER, "GET", "/v1/audit", None, 403),
    (PLANNER, "GET", "/v1/audit", None, 403),
    (VIEWER, "GET", "/v1/complaints/clusters", None, 200),
    (ADMIN, "GET", "/v1/audit", None, 200),
])
def test_authorization(client, demo, headers, method, path, body, expected):
    assert client.request(method, path, headers=headers, json=body).status_code == expected


def test_tenant_isolation(client, demo):
    aid, plan = demo["top"]["items"][0]["id"], demo["plan"]["result"]["plan_id"]
    theirs = client.get("/v1/risk/summary", headers=OTHER).json()
    assert theirs["assets"] == 3000 and theirs["model"]["held_out"] != demo["sum"]["model"]["held_out"]      # their own data, their own model
    for path in (f"/v1/assets/{aid}/risk", f"/v1/assets/{aid}/nearby", f"/v1/plans/{plan}/outcomes"):
        assert client.get(path, headers=OTHER).status_code == 404, path
    assert client.post("/v1/inspections", headers=OTHER, json={"asset_id": aid, "condition_score": 50}).status_code == 404
    own = client.get("/v1/assets?limit=1", headers=OTHER).json()["items"][0]
    assert client.get(f"/v1/plans/{plan}/outcomes?compare_to={plan}", headers=VIEWER).status_code == 200
    assert sum(len(client.get(f"/v1/map/tiles/12/{930 + i % 2}/{1560 + i // 2}", headers=OTHER).json()["cells"]) for i in range(4)) < 2600
    assert sum(c[3] for i in range(4) for c in client.get(f"/v1/map/tiles/12/{930 + i % 2}/{1560 + i // 2}", headers=OTHER).json()["cells"]) == 3000
    client.post("/v1/assets:import", headers=OTHER, json={"type": "FeatureCollection", "features": [feature("THEIR-NEW")]})
    assert client.get("/v1/risk/summary", headers=OTHER).json()["assets"] == 3001
    with db.tx() as c:
        rows = c.execute("SELECT t.name, count(*) AS n FROM infrastructure_assets a JOIN tenants t ON t.id = a.tenant_id WHERE a.external_id = 'THEIR-NEW' GROUP BY 1").fetchall()
    assert [r["name"] for r in rows] == ["Town of Second Tenant"] and client.get(f"/v1/assets/{own['id']}/risk", headers=VIEWER).status_code == 404
    a = client.post("/v1/plans:optimize", headers=OTHER, json={"name": "Their plan", "annual_budgets": [2_000_000] * 3, "time_limit_seconds": 5}).json()
    jobs.drain()
    their_plan = client.get(a["status_url"], headers=OTHER).json()["result"]
    assert their_plan["candidates"] < 200 and client.get(f"/v1/plans/{their_plan['plan_id']}/outcomes", headers=VIEWER).status_code == 404
