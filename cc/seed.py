"""Tenants and, for each, a city: assets, ten years of inspections and failures, a year of complaints, a trained failure
model, a risk score for every asset, complaint clusters and candidate capital projects.

    python -m cc.seed [--if-empty]
"""
import datetime
import hashlib
import pickle
import sys
import uuid

import numpy as np
from psycopg.types.json import Jsonb

from core import db

from . import complaints, model, planner, world

TENANTS = {"acme": ("City of Riverton", 10, 100_000), "other": ("Town of Second Tenant", 11, 3_000)}      # name, world seed, assets
ROLES = ["planner", "viewer", "admin"]
PREFIX = {"water_main": "WM", "road_segment": "RD", "storm_drain": "SD", "street_light": "SL", "traffic_signal": "TS", "facility": "FA"}
MODES = {"water_main": "break", "road_segment": "pothole or surface failure", "storm_drain": "collapse or blockage", "street_light": "outage", "traffic_signal": "malfunction", "facility": "building system failure"}


def token(tenant, role):
    """Demo credentials for local use only."""
    return f"{tenant}-{role}-demo"


def external_id(a, i):
    return f"{PREFIX[world.NAMES[a['cls'][i]]]}-{i:06d}"


def when(year, salt):
    return datetime.datetime(year, 1, 1, 12, tzinfo=datetime.UTC) + datetime.timedelta(days=int(salt) % 365)


def load_city(c, t, a, bundle, p5, pb, X):
    """Write one tenant's city. Returns counts."""
    n = a["n"]
    ids = [uuid.uuid5(t, external_id(a, i)) for i in range(n)]
    cls_id = {k: uuid.uuid5(t, f"class-{k}") for k in world.NAMES}
    lon, lat = world.to_lonlat(a["x"], a["y"])
    repair, service = world.consequence(a)
    cond, cost = X[:, 12], world.replacement_cost(a)
    db.load(c, "asset_classes", ["id", "tenant_id", "name", "default_life_years", "failure_model_key"], [(cls_id[k], t, k, world.CLASSES[k][1], model.VERSION) for k in world.NAMES])
    db.load(c, "infrastructure_assets", ["id", "tenant_id", "asset_class_id", "external_id", "installed_on", "material", "condition_score", "criticality", "attributes", "lon", "lat", "geometry", "x_m", "y_m", "district"],
            ((ids[i], t, cls_id[world.NAMES[a["cls"][i]]], external_id(a, i), datetime.date(int(a["installed"][i]), 7, 1), a["material"][i], None if np.isnan(cond[i]) else float(cond[i]), int(a["criticality"][i]),
              Jsonb({"diameter_mm": int(a["diameter"][i]), "length_m": round(float(a["length"][i]), 1), "soil_corrosivity": round(float(a["soil"][i]), 3), "flood_zone": bool(a["flood"][i]), "traffic": round(float(a["traffic"][i]), 3),
                     "material_life_years": float(a["life"][i]), "replacement_cost": float(cost[i])}),
              float(lon[i]), float(lat[i]), Jsonb(world.geometry(a, i)), float(a["x"][i]), float(a["y"][i]), world.DISTRICTS[a["district"][i]]) for i in range(n)))
    yr, idx, score = a["inspections"]
    db.copy(c, "inspections", ["id", "asset_id", "inspected_at", "condition_score", "observations"], ((uuid.uuid7(), ids[i], when(int(y), i * 7), float(s), Jsonb({})) for y, i, s in zip(yr, idx, score)))
    H = len(world.YEARS)
    ft, fi = np.where(a["fails"][:H])
    db.copy(c, "failures", ["id", "asset_id", "failed_at", "failure_mode", "repair_cost", "service_impact", "x_m", "y_m"],
            ((uuid.uuid7(), ids[i], when(world.YEARS[tt], i * 13 + tt * 101), MODES[world.NAMES[a["cls"][i]]], float(round(repair[i] * (0.8 + ((i * 31 + tt) % 40) / 100), 0)), Jsonb({"service_cost": float(service[i])}),
              float(a["x"][i]), float(a["y"][i])) for tt, i in zip(ft, fi)))
    db.copy(c, "risk_scores", ["id", "asset_id", "as_of", "horizon_years", "failure_probability", "consequence", "expected_loss", "model_version", "repair_cost", "age_only_probability", "features"],
            ((uuid.uuid7(), ids[i], world.TODAY, 5, round(float(p5[i]), 5), float(repair[i] + service[i]), round(float(p5[i] * (repair[i] + service[i])), 2), model.VERSION, float(repair[i]), round(float(pb[i]), 5),
              [None if np.isnan(v) else float(v) for v in X[i]]) for i in range(n)))
    # complaints: topic from the text, clusters over the last 90 days
    cp = a["complaints"]
    cats = list(world.COMPLAINTS)
    text = [world.COMPLAINTS[cats[k]][j % len(world.COMPLAINTS[cats[k]])] for k, j in zip(cp["cat"], cp["text"])]
    topic = np.array([complaints.classify(s) for s in text])
    clon, clat = world.to_lonlat(cp["x"], cp["y"])
    at = [datetime.datetime.combine(world.TODAY, datetime.time(9), datetime.UTC) - datetime.timedelta(days=int(365 - d), minutes=int(j * 53 % 600)) for j, d in enumerate(cp["day"])]
    cluster_of, clusters = [None] * len(text), []
    for tp in sorted(set(topic)):
        sel = np.where((topic == tp) & (cp["day"] >= 365 - complaints.WINDOW_DAYS))[0]
        labels = complaints.cluster(cp["x"][sel], cp["y"][sel])
        for lab in sorted(set(labels) - {-1}):
            mem = sel[labels == lab]
            cid = uuid.uuid5(t, f"cluster-{tp}-{lab}")
            mx, my = float(cp["x"][mem].mean()), float(cp["y"][mem].mean())
            lo, la = world.to_lonlat(mx, my)
            for j in mem:
                cluster_of[j] = cid
            clusters.append((cid, t, tp, float(lo), float(la), mx, my, len(mem), int((cp["day"][mem] >= 335).sum()), float(np.hypot(cp["x"][mem] - mx, cp["y"][mem] - my).max()), min(at[j] for j in mem), max(at[j] for j in mem),
                             text[mem[0]], complaints.VERSION))
    db.load(c, "complaints", ["id", "tenant_id", "submitted_at", "category", "description", "lon", "lat", "x_m", "y_m", "cluster_id"],
            ((uuid.uuid7(), t, at[j], topic[j], text[j], float(clon[j]), float(clat[j]), float(cp["x"][j]), float(cp["y"][j]), cluster_of[j]) for j in range(len(text))))
    db.load(c, "complaint_clusters", ["id", "tenant_id", "category", "lon", "lat", "x_m", "y_m", "complaints", "last_30_days", "radius_m", "first_at", "last_at", "sample", "detector"], clusters)
    # candidate projects
    projects = planner.candidates(a, p5, cond)
    pid = [uuid.uuid5(t, p["key"]) for p in projects]
    db.load(c, "capital_projects", ["id", "tenant_id", "name", "project_type", "estimated_cost", "status", "key", "details"],
            ((pid[k], t, p["name"], p["project_type"], p["cost"], "candidate", p["key"], Jsonb({kk: p[kk] for kk in ("group", "asset_class", "treatment", "district", "equity", "block", "effectiveness", "annual_failures", "annual_repair", "annual_loss",
                                                                                                                 "mean_condition", "mean_probability")}
                                                                                               | {"lon": float(lon[p["assets"]].mean()), "lat": float(lat[p["assets"]].mean()), "district_name": world.DISTRICTS[p["district"]]})) for k, p in enumerate(projects)))
    lam = model.annual_rate(p5)
    db.copy(c, "project_assets", ["project_id", "asset_id", "treatment", "risk_reduction"],
            ((pid[k], ids[i], p["treatment"], round(float(lam[i] * (repair[i] + service[i]) * p["effectiveness"]), 2)) for k, p in enumerate(projects) for i in p["assets"]))
    return {"assets": n, "inspections": len(yr), "failures": len(ft), "complaints": len(text), "clusters": len(clusters), "projects": len(projects)}


def main(if_empty=False):
    db.migrate()
    with db.tx() as c:
        if if_empty and c.execute("SELECT 1 FROM tenants LIMIT 1").fetchone():
            return print("already seeded")
    out = {}
    for key, (name, seed, n) in TENANTS.items():
        a = world.build(seed, n)
        t = uuid.uuid5(uuid.NAMESPACE_DNS, f"{key}.city-capital.example")
        gbm, age, metrics = model.train(a)
        X = model.features(a, world.TODAY.year)
        p5, pb = gbm.predict_proba(X)[:, 1], age.predict_proba(X)[:, 1]
        bundle = {"model": gbm, "age_only": age, "typical": model.typical(X), "rate_by_age": {k: model.rate_by_age(a, i) for i, k in enumerate(world.NAMES)}}
        with db.tx() as c:
            c.execute("INSERT INTO tenants (id, name) VALUES (%s,%s)", [t, name])
            for role in ROLES:
                c.execute("INSERT INTO api_tokens VALUES (%s,%s,%s,%s,%s)", [hashlib.sha256(token(key, role).encode()).hexdigest(), t, uuid.uuid5(t, role), f"{role} ({name})", role])
            c.execute("INSERT INTO model_registry (name, version, data_snapshot, metrics, baseline, artifact) VALUES (%s,%s,%s,%s,%s,%s)",      # one model per tenant: a city's history never trains another city's model
                      [f"failure-model:{t}", model.VERSION, f"features 2016-2020, labels 2021-2025, {metrics['train_assets']} assets; {metrics['test_assets']} held out", Jsonb({k: v for k, v in metrics.items() if k != "baseline"}),
                       Jsonb({"name": "failure rate by age decile, per class", **metrics["baseline"]}), pickle.dumps(bundle)])
        with db.tx(t) as c:
            counts = load_city(c, t, a, bundle, p5, pb, X)
        out[key] = {"tenant": t, "world": a, "metrics": metrics, "p5": p5, **counts}
        print(f"{name}: " + ", ".join(f"{v:,} {k}" for k, v in counts.items()) + f"; model AUC {metrics['model']['auc']} (age only {metrics['baseline']['auc']})")
    print("demo tokens:", ", ".join(token(t, r) for t in TENANTS for r in ROLES))
    return out


if __name__ == "__main__":
    main("--if-empty" in sys.argv)
