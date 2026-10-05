"""Public API (modular monolith). Blueprint services map to: gis-ingestion + asset-registry (import, assets), inspection-service,
failure-model + risk-engine (cc/model.py), complaint-intelligence (cc/complaints.py), capital-optimizer (cc/planner.py), map-api (tiles).
cv-inspection is not built.

    uvicorn cc.api:app          python -m core.jobs cc.api      # the worker runs the capital-plan solver
"""
import datetime
import functools
import pickle
import uuid

import numpy as np
from fastapi import Depends, Header
from fastapi.encoders import jsonable_encoder
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import complaints, model, planner, world

READ = {"city:read", "jobs:read"}
WRITE = READ | {"assets:import", "inspections:write", "plans:write"}
PERMISSIONS = {"viewer": READ, "planner": WRITE, "admin": WRITE | {"audit:read"}}
app = create_app("city-capital-planner", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
ASSET = """SELECT a.id, a.external_id, k.name AS asset_class, a.installed_on, a.material, a.condition_score, a.criticality, a.district, a.lon, a.lat, a.geometry, a.attributes, a.x_m, a.y_m,
                  r.failure_probability::float AS probability, r.age_only_probability::float AS age_only_probability, r.consequence::float AS consequence, r.repair_cost::float AS repair_cost, r.expected_loss::float AS expected_loss
             FROM infrastructure_assets a JOIN asset_classes k ON k.id = a.asset_class_id JOIN risk_scores r ON r.asset_id = a.id"""


def system_ctx(job):
    return Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")


@functools.lru_cache(maxsize=8)
def bundle(tenant_id):
    """The tenant's production failure model with its comparison tables (unpickled once per process)."""
    with db.tx() as c:
        row = c.execute("SELECT version, metrics, baseline, artifact, data_snapshot FROM model_registry WHERE name = %s AND state = 'production'", [f"failure-model:{tenant_id}"]).fetchone()
    if not row:
        raise Problem(409, "no_model", "no failure model has been trained for this tenant")
    return {**pickle.loads(row["artifact"]), "version": row["version"], "metrics": row["metrics"], "baseline": row["baseline"], "data_snapshot": row["data_snapshot"]}


def get_asset(c, asset_id):
    a = c.execute(ASSET + " WHERE a.id = %s", [asset_id]).fetchone()
    if not a:
        raise Problem(404, "asset_not_found")
    return a


# ---------------------------------------------------------------- risk overview + map

@app.get("/v1/risk/summary", tags=["risk"], summary="Citywide picture: assets, expected failures and expected loss by class, and how good the model is")
def risk_summary(ctx: Ctx = Depends(auth("city:read"))):
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute("""SELECT k.name AS asset_class, count(*) AS assets, round(avg(extract(year FROM age(%s, a.installed_on)))) AS mean_age, sum(-ln(1 - least(r.failure_probability, 0.999)) / 5)::float AS expected_failures_per_year,
                                   sum(r.expected_loss)::float AS expected_loss_5y, count(*) FILTER (WHERE r.failure_probability >= 0.3) AS high_risk
                              FROM infrastructure_assets a JOIN asset_classes k ON k.id = a.asset_class_id JOIN risk_scores r ON r.asset_id = a.id GROUP BY 1 ORDER BY 5 DESC""", [world.TODAY]).fetchall()
        hist = c.execute("SELECT extract(year FROM f.failed_at)::int AS year, count(*) AS failures, sum(f.repair_cost)::float AS repair_cost FROM failures f JOIN infrastructure_assets a ON a.id = f.asset_id GROUP BY 1 ORDER BY 1").fetchall()
        districts = c.execute("SELECT a.district, sum(r.expected_loss)::float AS expected_loss_5y, count(*) AS assets FROM infrastructure_assets a JOIN risk_scores r ON r.asset_id = a.id GROUP BY 1 ORDER BY 2 DESC").fetchall()
    b = bundle(ctx.tenant_id)
    return jsonable_encoder({"as_of": world.TODAY, "horizon_years": 5, "assets": sum(r["assets"] for r in rows), "expected_failures_per_year": round(sum(r["expected_failures_per_year"] for r in rows)),
                             "expected_loss_5y": round(sum(r["expected_loss_5y"] for r in rows)), "by_class": rows, "history": hist, "districts": districts, "equity_priority_districts": sorted(world.DISTRICTS[d] for d in world.EQUITY),
                             "model": {"version": b["version"], "trained_on": b["data_snapshot"], "held_out": b["metrics"]["model"], "age_only_baseline": {k: v for k, v in b["baseline"].items() if k != "name"},
                                       "calibration": b["metrics"]["calibration"]}})


@app.get("/v1/map/tiles/{z}/{x}/{y}", tags=["map"], summary="Risk-weighted tile: blocks of summed expected loss, or single assets when zoomed in (JSON, not vector-tile binary)")
def tile(z: int, x: int, y: int, ctx: Ctx = Depends(auth("city:read"))):
    if not (10 <= z <= 17) or not (0 <= x < 2 ** z) or not (0 <= y < 2 ** z):
        raise Problem(422, "bad_tile", "zoom must be 10 to 17 and x, y inside the grid")
    w, s, e, n = world.tile_bounds(z, x, y)
    (x0, x1), (y0, y1) = world.metres([w, e], [s, n])
    box = [float(x0), float(x1), float(y0), float(y1)]
    with db.tx(ctx.tenant_id) as c:
        if z >= 15:
            rows = c.execute(ASSET + " WHERE a.x_m >= %s AND a.x_m < %s AND a.y_m >= %s AND a.y_m < %s ORDER BY r.expected_loss DESC LIMIT 600", box).fetchall()
            return jsonable_encoder({"z": z, "x": x, "y": y, "bounds": [w, s, e, n], "kind": "assets",
                                     "features": [{"id": r["id"], "external_id": r["external_id"], "asset_class": r["asset_class"], "geometry": r["geometry"], "probability": r["probability"], "expected_loss": r["expected_loss"]} for r in rows]})
        cell = 300 if z <= 12 else 150
        rows = c.execute("""SELECT floor(a.x_m / %s)::int AS cx, floor(a.y_m / %s)::int AS cy, count(*) AS assets, sum(r.expected_loss)::float AS expected_loss, max(r.failure_probability)::float AS max_probability
                              FROM infrastructure_assets a JOIN risk_scores r ON r.asset_id = a.id WHERE a.x_m >= %s AND a.x_m < %s AND a.y_m >= %s AND a.y_m < %s GROUP BY 1, 2""", [cell, cell, *box]).fetchall()
    lon, lat = world.to_lonlat(np.array([(r["cx"] + 0.5) * cell for r in rows]), np.array([(r["cy"] + 0.5) * cell for r in rows]))
    return {"z": z, "x": x, "y": y, "bounds": [w, s, e, n], "kind": "blocks", "cell_m": cell, "columns": ["lon", "lat", "expected_loss", "assets", "max_probability"],
            "cells": [[round(float(lo), 5), round(float(la), 5), round(r["expected_loss"]), r["assets"], round(r["max_probability"], 3)] for r, lo, la in zip(rows, lon, lat)]}


# ---------------------------------------------------------------- assets

@app.get("/v1/assets", tags=["assets"], summary="Assets ranked by expected loss or failure probability")
def list_assets(asset_class: str | None = None, district: str | None = None, order: str = "expected_loss", limit: int = 20, ctx: Ctx = Depends(auth("city:read"))):
    if order not in ("expected_loss", "probability"):
        raise Problem(422, "bad_order", "order must be expected_loss or probability")
    col = {"expected_loss": "r.expected_loss", "probability": "r.failure_probability"}[order]
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute(ASSET + f" WHERE (%s::text IS NULL OR k.name = %s) AND (%s::text IS NULL OR a.district = %s) ORDER BY {col} DESC, a.external_id LIMIT %s", [asset_class, asset_class, district, district, max(1, min(limit, 200))]).fetchall()
    return jsonable_encoder({"count": len(rows), "items": [{k: v for k, v in r.items() if k not in ("x_m", "y_m", "geometry")} for r in rows]})


@app.get("/v1/assets/{asset_id}/risk", tags=["assets"], summary="Failure probability, consequence and the evidence behind them")
def asset_risk(asset_id: uuid.UUID, ctx: Ctx = Depends(auth("city:read"))):
    with db.tx(ctx.tenant_id) as c:
        a = get_asset(c, asset_id)
        feats = c.execute("SELECT features, model_version, as_of FROM risk_scores WHERE asset_id = %s", [asset_id]).fetchone()
        fails = c.execute("SELECT failed_at, failure_mode, repair_cost::float AS repair_cost FROM failures WHERE asset_id = %s ORDER BY failed_at DESC", [asset_id]).fetchall()
        insp = c.execute("SELECT inspected_at, condition_score::float AS condition_score FROM inspections WHERE asset_id = %s ORDER BY inspected_at DESC LIMIT 5", [asset_id]).fetchall()
        rank = c.execute("""SELECT count(*) FILTER (WHERE r.expected_loss > %s) + 1 AS rank, count(*) AS of, percentile_cont(0.5) WITHIN GROUP (ORDER BY r.failure_probability)::float AS median_probability
                              FROM risk_scores r JOIN infrastructure_assets x ON x.id = r.asset_id JOIN asset_classes k ON k.id = x.asset_class_id WHERE k.name = %s""", [a["expected_loss"], a["asset_class"]]).fetchone()
    b = bundle(ctx.tenant_id)
    row = np.array([np.nan if v is None else v for v in feats["features"]], dtype=float)
    p, evidence = model.explain(b["model"], None, row, b["typical"][int(row[0])])
    for e in evidence:
        if e["feature"] == "material":
            e["value"], e["typical"] = model.MATERIALS[int(e["value"])], model.MATERIALS[int(e["typical"])]
    return jsonable_encoder({"asset": {k: v for k, v in a.items() if k not in ("x_m", "y_m")}, "as_of": feats["as_of"], "horizon_years": 5, "failure_probability": a["probability"], "age_only_probability": a["age_only_probability"],
                             "class_median_probability": round(rank["median_probability"], 4), "rank_in_class_by_expected_loss": rank["rank"], "class_size": rank["of"],
                             "consequence": {"total": a["consequence"], "emergency_repair": a["repair_cost"], "service_and_disruption": a["consequence"] - a["repair_cost"], "basis": "published cost tables by class, size, traffic and criticality; not learned"},
                             "expected_loss": a["expected_loss"], "expected_failures_per_year": round(float(model.annual_rate(np.array([a["probability"]]))[0]), 3),
                             "evidence": evidence[:7], "evidence_note": "Each effect is the change in probability if that one fact were typical for the class. Effects are not additive.",
                             "failures": fails, "inspections": insp, "rate_by_age_for_material": b["rate_by_age"].get(a["asset_class"], {}).get(a["material"], []),
                             "rate_by_age_other_materials": {k: v for k, v in b["rate_by_age"].get(a["asset_class"], {}).items() if k != a["material"]}, "model_version": feats["model_version"]})


@app.get("/v1/assets/{asset_id}/nearby", tags=["assets"], summary="Past failures, neighbouring assets and complaint clusters around an asset")
def nearby(asset_id: uuid.UUID, radius_m: float = 400, ctx: Ctx = Depends(auth("city:read"))):
    radius_m = max(50.0, min(radius_m, 1500.0))
    with db.tx(ctx.tenant_id) as c:
        a = get_asset(c, asset_id)
        box = [a["x_m"] - radius_m, a["x_m"] + radius_m, a["y_m"] - radius_m, a["y_m"] + radius_m]
        near = "sqrt((%s - {t}.x_m)^2 + (%s - {t}.y_m)^2) <= %s"
        pt = [a["x_m"], a["y_m"], radius_m]
        fails = c.execute(f"""SELECT extract(year FROM f.failed_at)::int AS year, k.name AS asset_class, count(*) AS failures FROM failures f JOIN infrastructure_assets x ON x.id = f.asset_id JOIN asset_classes k ON k.id = x.asset_class_id
                               WHERE f.x_m BETWEEN %s AND %s AND f.y_m BETWEEN %s AND %s AND {near.format(t='f')} GROUP BY 1, 2 ORDER BY 1""", box + pt).fetchall()
        points = c.execute(f"""SELECT x.lon, x.lat, extract(year FROM f.failed_at)::int AS year, k.name AS asset_class FROM failures f JOIN infrastructure_assets x ON x.id = f.asset_id JOIN asset_classes k ON k.id = x.asset_class_id
                                WHERE f.x_m BETWEEN %s AND %s AND f.y_m BETWEEN %s AND %s AND {near.format(t='f')} ORDER BY f.failed_at DESC LIMIT 800""", box + pt).fetchall()
        assets = c.execute(ASSET + f" WHERE a.x_m BETWEEN %s AND %s AND a.y_m BETWEEN %s AND %s AND {near.format(t='a')} AND k.name = %s ORDER BY r.failure_probability DESC LIMIT 400", box + pt + [a["asset_class"]]).fetchall()
        clusters = c.execute(f"""SELECT q.id, q.category, q.lon, q.lat, q.complaints, q.last_30_days, q.radius_m, q.first_at, q.last_at, q.sample, round(sqrt((%s - q.x_m)^2 + (%s - q.y_m)^2)) AS distance_m
                                   FROM complaint_clusters q WHERE {near.format(t='q')} ORDER BY distance_m""", pt[:2] + pt).fetchall()
        reports = c.execute(f"SELECT m.lon, m.lat, m.category, m.submitted_at, m.cluster_id FROM complaints m WHERE m.submitted_at >= %s AND {near.format(t='m')} ORDER BY m.submitted_at DESC LIMIT 600",
                            [datetime.datetime.combine(world.TODAY, datetime.time(), datetime.UTC) - datetime.timedelta(days=complaints.WINDOW_DAYS)] + pt).fetchall()
        city = c.execute("""SELECT (SELECT count(*) FROM failures f JOIN infrastructure_assets x ON x.id = f.asset_id JOIN asset_classes k ON k.id = x.asset_class_id WHERE k.name = %s)::float /
                                   (SELECT count(*) FROM infrastructure_assets x JOIN asset_classes k ON k.id = x.asset_class_id WHERE k.name = %s) AS per_asset""", [a["asset_class"], a["asset_class"]]).fetchone()
    same = sum(f["failures"] for f in fails if f["asset_class"] == a["asset_class"])
    by_year = {}
    for f in fails:
        by_year.setdefault(f["year"], {})[f["asset_class"]] = f["failures"]
    return jsonable_encoder({"asset": {"id": a["id"], "external_id": a["external_id"], "asset_class": a["asset_class"], "lon": a["lon"], "lat": a["lat"], "geometry": a["geometry"]}, "radius_m": radius_m,
                             "failures_10y": sum(f["failures"] for f in fails), "same_class_failures_10y": same, "same_class_assets": len(assets), "failures_per_asset_here": round(same / max(1, len(assets)), 2),
                             "failures_per_asset_citywide": round(city["per_asset"], 2), "failures_by_year": [{"year": y, **v} for y, v in sorted(by_year.items())], "failure_points": points,
                             "neighbours": [{"id": x["id"], "external_id": x["external_id"], "geometry": x["geometry"], "probability": x["probability"], "material": x["material"], "installed_on": x["installed_on"]} for x in assets],
                             "complaint_clusters": clusters, "recent_complaints": reports, "complaint_window_days": complaints.WINDOW_DAYS})


class Feature(BaseModel):
    type: str = Field(pattern="^Feature$")
    geometry: dict
    properties: dict


class ImportIn(BaseModel):
    type: str = Field(pattern="^FeatureCollection$")
    features: list[Feature] = Field(min_length=1, max_length=2000)


@app.post("/v1/assets:import", tags=["assets"], summary="Import a GeoJSON FeatureCollection of assets; each is scored on arrival. Re-importing the same external ids updates in place")
def import_assets(body: ImportIn, ctx: Ctx = Depends(auth("assets:import")), idem: str | None = IdemKey):
    def work(c):
        b = bundle(ctx.tenant_id)
        classes = {r["name"]: r["id"] for r in c.execute("SELECT id, name FROM asset_classes")}
        created = updated = 0
        out = []
        for n, f in enumerate(body.features):
            p, g = f.properties, f.geometry
            try:
                name, ext, mat, year = p["asset_class"], str(p["external_id"])[:60], p["material"], int(p["installed_year"])
                coords = np.array(g["coordinates"], dtype=float).reshape(-1, 2)
                if g["type"] not in ("Point", "LineString") or name not in classes or mat not in model.MATERIALS or not (1850 <= year <= world.TODAY.year):
                    raise ValueError("unknown asset_class, material, geometry type or install year")
            except (KeyError, ValueError, TypeError) as e:
                raise Problem(422, "invalid_feature", f"feature {n}: {e}") from e
            lon, lat = float(coords[:, 0].mean()), float(coords[:, 1].mean())
            if not (world.WEST <= lon <= world.EAST and world.SOUTH <= lat <= world.NORTH):
                raise Problem(422, "outside_service_area", f"feature {n} ({ext}) is outside the city")
            x, y = (float(v) for v in world.metres(lon, lat))
            length = float(np.hypot(*(np.array(world.metres(coords[-1, 0], coords[-1, 1])) - np.array(world.metres(coords[0, 0], coords[0, 1]))))) if len(coords) > 1 else 0.0
            life = next(m[1] for m in world.CLASSES[name][3] if m[0] == mat) if any(m[0] == mat for m in world.CLASSES[name][3]) else world.CLASSES[name][1]
            attrs = {"diameter_mm": int(p.get("diameter_mm", 0)), "length_m": round(length, 1), "soil_corrosivity": float(p.get("soil_corrosivity", 0.5)), "flood_zone": bool(p.get("flood_zone", False)), "traffic": float(p.get("traffic", 0.5)),
                     "material_life_years": life}
            crit = int(min(5, max(1, p.get("criticality", 3))))
            aid = uuid.uuid5(ctx.tenant_id, ext)
            row = c.execute("""INSERT INTO infrastructure_assets (id, tenant_id, asset_class_id, external_id, installed_on, material, criticality, attributes, lon, lat, geometry, x_m, y_m, district) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                               ON CONFLICT (tenant_id, external_id) DO UPDATE SET installed_on = excluded.installed_on, material = excluded.material, criticality = excluded.criticality, attributes = excluded.attributes,
                                 lon = excluded.lon, lat = excluded.lat, geometry = excluded.geometry, x_m = excluded.x_m, y_m = excluded.y_m RETURNING id, (xmax = 0) AS inserted""",
                            [aid, ctx.tenant_id, classes[name], ext, datetime.date(year, 7, 1), mat, crit, Jsonb(attrs), lon, lat, Jsonb(g), x, y, world.DISTRICTS[min(3, int(y / world.SIZE_M * 4)) * 4 + min(3, int(x / world.SIZE_M * 4))]]).fetchone()
            created, updated = created + row["inserted"], updated + (not row["inserted"])
            near = c.execute("SELECT count(*) AS n FROM failures WHERE x_m BETWEEN %s AND %s AND y_m BETWEEN %s AND %s AND failed_at >= %s AND asset_id <> %s",
                             [x - 225, x + 225, y - 225, y + 225, datetime.datetime(world.TODAY.year - 5, 1, 1, tzinfo=datetime.UTC), row["id"]]).fetchone()["n"]
            own = c.execute("SELECT count(*) AS n FROM failures WHERE asset_id = %s AND failed_at >= %s", [row["id"], datetime.datetime(world.TODAY.year - 5, 1, 1, tzinfo=datetime.UTC)]).fetchone()["n"]
            age = world.TODAY.year - year
            X = np.array([world.NAMES.index(name), age, age / life, model.MATERIALS.index(mat), attrs["diameter_mm"], attrs["soil_corrosivity"], float(attrs["flood_zone"]), attrs["traffic"], crit, length, own, near, np.nan])
            arr = {"cls": np.array([world.NAMES.index(name)]), "traffic": np.array([attrs["traffic"]]), "criticality": np.array([crit]), "diameter": np.array([attrs["diameter_mm"]]), "flood": np.array([float(attrs["flood_zone"])])}
            repair, service = (float(v[0]) for v in world.consequence(arr))
            prob = float(b["model"].predict_proba(X[None])[0, 1])
            c.execute("""INSERT INTO risk_scores (id, asset_id, as_of, horizon_years, failure_probability, consequence, expected_loss, model_version, repair_cost, age_only_probability, features) VALUES (%s,%s,%s,5,%s,%s,%s,%s,%s,%s,%s)
                         ON CONFLICT (asset_id, as_of, horizon_years) DO UPDATE SET failure_probability = excluded.failure_probability, consequence = excluded.consequence, expected_loss = excluded.expected_loss,
                           age_only_probability = excluded.age_only_probability, features = excluded.features""",
                      [uuid.uuid7(), row["id"], world.TODAY, round(prob, 5), repair + service, round(prob * (repair + service), 2), b["version"], repair, round(float(b["age_only"].predict_proba(X[None])[0, 1]), 5), [None if np.isnan(v) else float(v) for v in X]])
            out.append({"id": row["id"], "external_id": ext, "failure_probability": round(prob, 5), "expected_loss": round(prob * (repair + service), 2), "nearby_failures_last_5y": near})
        audit.record(c, ctx, "assets.imported", "tenant", ctx.tenant_id, {"features": len(body.features), "created": created, "updated": updated, "model": b["version"]})
        return 200, {"features": len(body.features), "created": created, "updated": updated, "scored_with": b["version"], "items": out[:50]}
    return run(ctx, idem, body, work)


class InspectionIn(BaseModel):
    asset_id: uuid.UUID
    condition_score: float = Field(ge=1, le=100)
    observations: dict = Field(default_factory=dict)


@app.post("/v1/inspections", status_code=201, tags=["inspections"], summary="Record a field inspection; the asset is re-scored with the new condition at once")
def inspect(body: InspectionIn, ctx: Ctx = Depends(auth("inspections:write")), idem: str | None = IdemKey):
    def work(c):
        a = get_asset(c, body.asset_id)
        b = bundle(ctx.tenant_id)
        r = c.execute("SELECT id, features FROM risk_scores WHERE asset_id = %s FOR UPDATE", [body.asset_id]).fetchone()
        X = np.array([np.nan if v is None else v for v in r["features"]], dtype=float)
        X[model.FEATURES.index("last_condition_score")] = body.condition_score
        p = float(b["model"].predict_proba(X[None])[0, 1])
        iid = uuid.uuid7()
        c.execute("INSERT INTO inspections (id, asset_id, inspected_at, inspector_id, condition_score, observations) VALUES (%s,%s,now(),%s,%s,%s)", [iid, body.asset_id, ctx.actor_id, body.condition_score, Jsonb(body.observations)])
        c.execute("UPDATE infrastructure_assets SET condition_score = %s WHERE id = %s", [body.condition_score, body.asset_id])
        c.execute("UPDATE risk_scores SET failure_probability = %s, expected_loss = %s, features = %s WHERE id = %s", [round(p, 5), round(p * a["consequence"], 2), [None if np.isnan(v) else float(v) for v in X], r["id"]])
        audit.record(c, ctx, "inspection.recorded", "asset", body.asset_id, {"external_id": a["external_id"], "condition_score": body.condition_score, "probability_before": a["probability"], "probability_after": round(p, 5), "model": b["version"]})
        return 201, {"id": iid, "asset_id": body.asset_id, "external_id": a["external_id"], "condition_score": {"before": a["condition_score"], "after": body.condition_score},
                     "failure_probability": {"before": a["probability"], "after": round(p, 5)}, "expected_loss": {"before": a["expected_loss"], "after": round(p * a["consequence"], 2)},
                     "note": "Candidate projects keep the risk they were built with until the next full scoring run."}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- complaints

@app.get("/v1/complaints/clusters", tags=["complaints"], summary="Places where reports of one topic are piling up, most recent activity first")
def clusters(category: str | None = None, limit: int = 20, ctx: Ctx = Depends(auth("city:read"))):
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute("""SELECT id, category, lon, lat, complaints, last_30_days, radius_m, first_at, last_at, sample FROM complaint_clusters WHERE (%s::text IS NULL OR category = %s)
                             ORDER BY last_30_days DESC, complaints DESC, id LIMIT %s""", [category, category, max(1, min(limit, 200))]).fetchall()
        total = c.execute("""SELECT count(*) AS clusters, coalesce(sum(complaints), 0) AS clustered, (SELECT count(*) FROM complaints WHERE submitted_at >= %s AND (%s::text IS NULL OR category = %s)) AS reports
                               FROM complaint_clusters WHERE (%s::text IS NULL OR category = %s)""",
                          [datetime.datetime.combine(world.TODAY, datetime.time(), datetime.UTC) - datetime.timedelta(days=complaints.WINDOW_DAYS), category, category, category, category]).fetchone()
    return jsonable_encoder({**total, "window_days": complaints.WINDOW_DAYS, "rule": f"at least {complaints.MIN_REPORTS} reports of one topic within {complaints.EPS_M:.0f} m of each other", "detector": complaints.VERSION, "items": rows})


# ---------------------------------------------------------------- capital planning

def load_projects(c):
    """Candidate projects in the optimizer's shape, in a stable order, with their database ids."""
    rows = c.execute("SELECT id, name, project_type, estimated_cost::float AS cost, key, details FROM capital_projects WHERE status = 'candidate' ORDER BY key").fetchall()
    members = {}
    for r in c.execute("SELECT project_id, asset_id FROM project_assets"):
        members.setdefault(r["project_id"], []).append(r["asset_id"])
    return [{**r["details"], "id": r["id"], "name": r["name"], "project_type": r["project_type"], "cost": r["cost"], "key": r["key"], "block": tuple(r["details"]["block"]), "assets": members.get(r["id"], [])} for r in rows]


@app.get("/v1/projects/summary", tags=["planning"], summary="The backlog of candidate projects against a proposed annual budget")
def projects_summary(annual_budget: float = 30_000_000, years: int = 5, ctx: Ctx = Depends(auth("city:read"))):
    if not (1 <= years <= 10) or annual_budget <= 0:
        raise Problem(422, "bad_budget", "annual_budget must be positive and years between 1 and 10")
    with db.tx(ctx.tenant_id) as c:
        rows = c.execute("""SELECT project_type, count(*) AS projects, sum(estimated_cost)::float AS cost, sum((details->>'annual_loss')::float) AS annual_loss, sum((details->>'annual_failures')::float) AS annual_failures
                              FROM capital_projects WHERE status = 'candidate' GROUP BY 1 ORDER BY 3 DESC""").fetchall()
        assets = c.execute("SELECT count(DISTINCT asset_id) AS n FROM project_assets").fetchone()["n"]
        city = c.execute("SELECT sum(-ln(1 - least(failure_probability, 0.999)) / 5 * consequence)::float AS annual_loss FROM risk_scores r JOIN infrastructure_assets a ON a.id = r.asset_id").fetchone()
    exclusive = [r for r in rows if not r["project_type"].endswith("relining")]      # relining is an alternative to replacing the same mains, not extra backlog
    backlog = sum(r["cost"] for r in exclusive)
    return jsonable_encoder({"candidate_projects": sum(r["projects"] for r in rows), "assets_in_candidates": assets, "backlog_cost": round(backlog), "annual_budget": annual_budget, "years": years, "total_budget": annual_budget * years,
                             "budget_share_of_backlog": round(annual_budget * years / backlog, 4), "annual_expected_loss_citywide": round(city["annual_loss"]),
                             "annual_expected_loss_in_candidates": round(sum(r["annual_loss"] for r in exclusive)), "by_type": rows,
                             "how_candidates_are_built": "the riskiest quarter of mains, road segments and drains, bundled by 300 m block; the riskiest 5% of signals and facilities one by one; relining offered as a cheaper alternative for every main bundle"})


class Constraints(BaseModel):
    equity_min_share: float = Field(0.35, ge=0, le=0.9, description="Minimum share of spend in equity-priority districts")
    dig_once: bool = Field(True, description="Never lay a main after the road above it has been resurfaced; share the trench when both happen in one year")


class PlanIn(BaseModel):
    name: str = Field(min_length=3, max_length=80)
    annual_budgets: list[float] = Field(min_length=1, max_length=10)
    constraints: Constraints = Field(default_factory=Constraints)
    time_limit_seconds: float = Field(20, ge=2, le=60)


@app.post("/v1/plans:optimize", status_code=202, tags=["planning"], summary="Choose and schedule projects under annual budgets (job)")
def optimize(body: PlanIn, ctx: Ctx = Depends(auth("plans:write")), idem: str | None = IdemKey):
    if any(b <= 0 for b in body.annual_budgets):
        raise Problem(422, "bad_budget", "every annual budget must be positive")
    return run(ctx, idem, body, lambda c: (202, jobs.enqueue(c, ctx, "plan.optimize", body.model_dump(mode="json"))))


@jobs.handler("plan.optimize")
def optimize_job(c, job):
    p = job["payload"]
    projects = load_projects(c)
    if not projects:
        raise RuntimeError("no candidate projects")
    budgets, k = p["annual_budgets"], p["constraints"]
    res = planner.optimize(projects, budgets, k["equity_min_share"], k["dig_once"], p["time_limit_seconds"])
    if res["objective"] is None:
        raise RuntimeError(f"solver returned {res['status']}")
    methods = {"optimized": res["selection"], "worst_first": planner.worst_first(projects, budgets)["selection"], "ratio_greedy": planner.ratio_greedy(projects, budgets)["selection"]}
    outcomes = {m: planner.outcomes(projects, sel, budgets) for m, sel in methods.items()}
    sid = uuid.uuid7()
    c.execute("INSERT INTO planning_scenarios (id, tenant_id, name, annual_budgets, constraints, outcomes) VALUES (%s,%s,%s,%s,%s,%s)",
              [sid, job["tenant_id"], p["name"], Jsonb(budgets), Jsonb(k), Jsonb({**outcomes, "solver": {"version": planner.VERSION, "status": res["status"], "runtime_ms": res["runtime_ms"], "candidates": len(projects),
                                                                                             "decisions": len(projects) * len(budgets), "gap": round((res["bound"] - res["objective"]) / max(1.0, res["objective"]), 5)}})])
    db.copy(c, "scenario_projects", ["scenario_id", "project_id", "method", "start_year"], [(sid, projects[i]["id"], m, y) for m in ("optimized", "worst_first") for i, y in methods[m].items()])
    audit.record(c, system_ctx(job), "plan.optimized", "planning_scenario", sid, {"name": p["name"], "total_budget": sum(budgets), "solver": planner.VERSION, "status": res["status"], "projects": len(res["selection"]),
                                                                                 "expected_loss_avoided": outcomes["optimized"]["expected_loss_avoided"], "equity_min_share": k["equity_min_share"]})
    return {"plan_id": sid, "solver_status": res["status"], "runtime_ms": res["runtime_ms"], "candidates": len(projects), "decisions": len(projects) * len(budgets), "projects_selected": len(res["selection"]),
            "expected_loss_avoided": outcomes["optimized"]["expected_loss_avoided"]}


def get_plan(c, plan_id):
    s = c.execute("SELECT * FROM planning_scenarios WHERE id = %s", [plan_id]).fetchone()
    if not s:
        raise Problem(404, "plan_not_found")
    return s


@app.get("/v1/plans/{plan_id}/outcomes", tags=["planning"], summary="Expected failures, cost and risk reduction of a plan, beside two baselines and optionally another plan")
def plan_outcomes(plan_id: uuid.UUID, compare_to: uuid.UUID | None = None, ctx: Ctx = Depends(auth("city:read"))):
    with db.tx(ctx.tenant_id) as c:
        s = get_plan(c, plan_id)
        other = get_plan(c, compare_to) if compare_to else None
        chosen = c.execute("""SELECT p.id, p.name, p.project_type, p.estimated_cost::float AS cost, x.start_year, (p.details->>'lon')::float AS lon, (p.details->>'lat')::float AS lat, p.details->>'district_name' AS district,
                                     (p.details->>'equity')::boolean AS equity, (p.details->>'annual_loss')::float * (p.details->>'effectiveness')::float AS annual_loss_avoided, (p.details->>'mean_probability')::float AS mean_probability,
                                     (SELECT count(*) FROM project_assets pa WHERE pa.project_id = p.id) AS assets
                                FROM scenario_projects x JOIN capital_projects p ON p.id = x.project_id WHERE x.scenario_id = %s AND x.method = 'optimized' ORDER BY annual_loss_avoided DESC""", [plan_id]).fetchall()
        base_pts = c.execute("SELECT (p.details->>'lon')::float AS lon, (p.details->>'lat')::float AS lat FROM scenario_projects x JOIN capital_projects p ON p.id = x.project_id WHERE x.scenario_id = %s AND x.method = 'worst_first'", [plan_id]).fetchall()
        dropped = c.execute("""SELECT p.name, p.estimated_cost::float AS cost, (p.details->>'annual_loss')::float * (p.details->>'effectiveness')::float AS annual_loss_avoided FROM scenario_projects x JOIN capital_projects p ON p.id = x.project_id
                                WHERE x.scenario_id = %s AND x.method = 'optimized' AND x.project_id NOT IN (SELECT project_id FROM scenario_projects WHERE scenario_id = %s AND method = 'optimized')
                                ORDER BY 3 DESC LIMIT 6""", [compare_to, plan_id]).fetchall() if other else []
        n_dropped = c.execute("""SELECT count(*) AS n FROM scenario_projects x WHERE x.scenario_id = %s AND x.method = 'optimized' AND x.project_id NOT IN (SELECT project_id FROM scenario_projects WHERE scenario_id = %s AND method = 'optimized')""",
                              [compare_to, plan_id]).fetchone()["n"] if other else 0
        city = c.execute("SELECT sum(-ln(1 - least(failure_probability, 0.999)) / 5)::float AS failures, sum(-ln(1 - least(failure_probability, 0.999)) / 5 * consequence)::float AS loss FROM risk_scores r JOIN infrastructure_assets a ON a.id = r.asset_id").fetchone()
    o = s["outcomes"]
    opt, wf = o["optimized"], o["worst_first"]
    out = {"plan_id": plan_id, "name": s["name"], "annual_budgets": s["annual_budgets"], "constraints": s["constraints"], "solver": o["solver"], "optimized": opt, "worst_first": wf, "ratio_greedy": o["ratio_greedy"],
           "do_nothing": {"expected_failures_in_window": round(city["failures"] * planner.WINDOW), "expected_loss_in_window": round(city["loss"] * planner.WINDOW), "window_years": planner.WINDOW,
                          "assumption": "today's failure rates held flat for the window; in the simulated city they are rising, so this understates it"},
           "versus_worst_first": {"risk_reduction_per_dollar": [opt["risk_reduction_per_dollar"], wf["risk_reduction_per_dollar"]], "times_better": round(opt["risk_reduction_per_dollar"] / max(1e-9, wf["risk_reduction_per_dollar"]), 2),
                                  "extra_expected_loss_avoided": opt["expected_loss_avoided"] - wf["expected_loss_avoided"], "extra_failures_avoided": round(opt["failures_avoided"] - wf["failures_avoided"], 1)},
           "top_projects": chosen[:12], "project_points": [[p["lon"], p["lat"], p["start_year"], round(p["cost"])] for p in chosen], "worst_first_points": [[p["lon"], p["lat"]] for p in base_pts]}
    if other:
        oo = other["outcomes"]["optimized"]
        out["compared_to"] = {"plan_id": compare_to, "name": other["name"], "budget": oo["budget"], "budget_change": round(opt["budget"] / oo["budget"] - 1, 4), "optimized": oo,
                              "expected_loss_avoided_change": opt["expected_loss_avoided"] - oo["expected_loss_avoided"], "expected_loss_avoided_change_share": round(opt["expected_loss_avoided"] / oo["expected_loss_avoided"] - 1, 4),
                              "additional_expected_failures": round(oo["failures_avoided"] - opt["failures_avoided"], 1), "additional_emergency_repair_cost": oo["emergency_repair_avoided"] - opt["emergency_repair_avoided"],
                              "additional_expected_loss": oo["expected_loss_avoided"] - opt["expected_loss_avoided"], "budget_saved": oo["budget"] - opt["budget"], "projects_dropped": n_dropped, "largest_dropped": dropped}
    return jsonable_encoder(out)
