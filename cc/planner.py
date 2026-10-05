"""capital-optimizer: candidate projects from the risk scores, a mixed-integer plan under annual budgets, and the
worst-first baseline most capital plans still resemble.

A project bundles the high-risk assets of one class in one 300 m block. Choosing it in year y buys (WINDOW - y) years of its
annual expected loss, times the treatment's effectiveness.
"""
import time

import numpy as np
from ortools.sat.python import cp_model

from . import model, world

VERSION = "capital-mip-1.0.0"
BLOCK = 300.0
WINDOW = 10                                  # years over which a project's benefit is counted
TREATMENTS = {"water_main": [("replacement", 1.0, 0.95), ("relining", 0.45, 0.60)], "road_segment": [("resurfacing", 1.0, 0.90)], "storm_drain": [("replacement", 1.0, 0.95)],
              "traffic_signal": [("replacement", 1.0, 0.95)], "facility": [("renewal", 0.35, 0.70)]}      # (treatment, share of replacement cost, share of risk removed)
BUNDLE_DISCOUNT = 0.92
SHARED_TRENCH = 0.30                         # share of a resurfacing project's cost saved when the main under it is done the same year


def candidates(a, p5, condition):
    """-> list of project dicts. a: world-shaped arrays (cls, x, y, district, ...); p5: five-year probabilities; condition: latest scores."""
    repair, service = world.consequence(a)
    cost = world.replacement_cost(a)
    lam = model.annual_rate(p5)
    bx, by = (a["x"] // BLOCK).astype(int), (a["y"] // BLOCK).astype(int)
    out = []
    for ci, name in enumerate(world.NAMES):
        if name not in TREATMENTS:
            continue
        m = a["cls"] == ci
        single = name in ("traffic_signal", "facility")
        cut = np.quantile(p5[m], 0.95 if single else 0.75)
        idx = np.where(m & (p5 >= cut))[0]
        groups = {}
        for i in idx:
            groups.setdefault((int(i),) if single else (int(bx[i]), int(by[i])), []).append(int(i))
        for key, members in sorted(groups.items()):
            if not single and len(members) < 2:
                continue
            g = np.array(members)
            d = int(np.bincount(a["district"][g]).argmax())
            block = f"{chr(65 + (key[0] if not single else int(bx[g[0]])) % 26)}{(key[1] if not single else int(by[g[0]])):02d}"
            for treatment, cost_share, eff in TREATMENTS[name]:
                out.append({"key": f"{name}:{block}:{g[0]}:{treatment}", "group": f"{name}:{block}:{g[0]}", "asset_class": name, "treatment": treatment, "project_type": f"{name}_{treatment}",
                            "name": f"{name.replace('_', ' ').capitalize()} {treatment}: {len(g)} asset{'s' if len(g) > 1 else ''}, {world.DISTRICTS[d]} block {block}", "assets": members, "district": d,
                            "equity": d in world.EQUITY, "block": (int(bx[g[0]]), int(by[g[0]])), "cost": float(round(cost[g].sum() * cost_share * (BUNDLE_DISCOUNT if len(g) > 1 else 1.0), -2)), "effectiveness": eff,
                            "annual_failures": float(lam[g].sum()), "annual_repair": float((lam[g] * repair[g]).sum()), "annual_loss": float((lam[g] * (repair[g] + service[g])).sum()),
                            "mean_condition": float(np.nanmean(condition[g])) if not np.isnan(condition[g]).all() else 50.0, "mean_probability": float(p5[g].mean())})
    return out


def dig_once_pairs(projects):
    """(road project index, water-main project index) sharing a block: the main must not be laid after the road is resurfaced."""
    mains = {}
    for i, p in enumerate(projects):
        if p["asset_class"] == "water_main":
            mains.setdefault(p["block"], []).append(i)
    return [(i, j) for i, p in enumerate(projects) if p["asset_class"] == "road_segment" for j in mains.get(p["block"], [])]


def optimize(projects, budgets, equity_min_share=0.0, dig_once=True, time_limit=20.0):
    """-> {selection: {project index: year 1..n}, status, runtime_ms, objective, bound}. Money is in thousands of dollars inside the model."""
    years = range(1, len(budgets) + 1)
    m = cp_model.CpModel()
    x = {(i, y): m.NewBoolVar("") for i in range(len(projects)) for y in years}
    k = lambda v: int(round(v / 1000))      # noqa: E731
    up = lambda v: int(-(-v // 1000))       # noqa: E731  costs round up, so a plan can never exceed a budget by rounding
    groups = {}
    for i, p in enumerate(projects):
        groups.setdefault(p["group"], []).append(i)
    for members in groups.values():                                          # one treatment per group of assets, once
        m.AddAtMostOne(x[(i, y)] for i in members for y in years)
    pairs = dig_once_pairs(projects) if dig_once else []
    by_road = {}
    for r, w in pairs:
        by_road.setdefault(r, []).append(w)
    shared = {(r, y): m.NewBoolVar("") for r in by_road for y in years}      # road r resurfaced in year y together with a main in its block
    for (r, y), z in shared.items():
        m.Add(z <= x[(r, y)])
        m.Add(z <= sum(x[(w, y)] for w in by_road[r]))
        for y2 in years:                                                     # dig once: the main is never laid after the road above it is resurfaced
            if y2 > y:
                m.Add(x[(r, y)] + sum(x[(w, y2)] for w in by_road[r]) <= 1)
    spend = {y: sum(x[(i, y)] * up(p["cost"]) for i, p in enumerate(projects)) - sum(z * k(SHARED_TRENCH * projects[r]["cost"]) for (r, yy), z in shared.items() if yy == y) for y in years}
    for y in years:
        m.Add(spend[y] <= k(budgets[y - 1]))
    if equity_min_share > 0:
        m.Add(100 * sum(x[(i, y)] * up(p["cost"]) for i, p in enumerate(projects) if p["equity"] for y in years) >= int(round(equity_min_share * 100)) * sum(x[(i, y)] * up(p["cost"]) for i, p in enumerate(projects) for y in years))
    m.Maximize(sum(x[(i, y)] * k(p["annual_loss"] * p["effectiveness"] * (WINDOW - y)) for i, p in enumerate(projects) for y in years))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    solver.parameters.relative_gap_limit = 0.002
    t = time.perf_counter()
    status = solver.StatusName(solver.Solve(m))
    ok = status in ("OPTIMAL", "FEASIBLE")
    return {"selection": {i: y for (i, y), v in x.items() if ok and solver.Value(v)}, "status": status, "runtime_ms": int(1000 * (time.perf_counter() - t)),
            "objective": solver.ObjectiveValue() * 1000 if ok else None, "bound": solver.BestObjectiveBound() * 1000 if ok else None, "solver": VERSION}


def worst_first(projects, budgets):
    """Baseline: replace whatever is in the worst inspected condition first, year by year, until the money runs out. No consequence, no coordination."""
    order = sorted((i for i, p in enumerate(projects) if p["treatment"] != "relining"), key=lambda i: (projects[i]["mean_condition"], projects[i]["key"]))
    left, sel = list(budgets), {}
    for y in range(len(budgets)):
        for i in order:
            if i not in sel and projects[i]["cost"] <= left[y]:
                sel[i] = y + 1
                left[y] -= projects[i]["cost"]
    return {"selection": sel, "status": "WORST_FIRST", "runtime_ms": 0, "solver": "worst-first"}


def ratio_greedy(projects, budgets):
    """A stronger baseline: best risk reduction per dollar first. Ignores equity and dig-once; one treatment per group."""
    order = sorted(range(len(projects)), key=lambda i: -projects[i]["annual_loss"] * projects[i]["effectiveness"] / projects[i]["cost"])
    left, sel, done = list(budgets), {}, set()
    for y in range(len(budgets)):
        for i in order:
            p = projects[i]
            if p["group"] not in done and p["cost"] <= left[y]:
                sel[i] = y + 1
                done.add(p["group"])
                left[y] -= p["cost"]
    return {"selection": sel, "status": "RATIO_GREEDY", "runtime_ms": 0, "solver": "ratio-greedy"}


def outcomes(projects, selection, budgets):
    """What a selection buys over the evaluation window, in expected terms."""
    n = len(budgets)
    spend = [0.0] * n
    risk = fails = repair = eq = 0.0
    by_type = {}
    for i, y in selection.items():
        p = projects[i]
        yrs = (WINDOW - y) * p["effectiveness"]
        spend[y - 1] += p["cost"]
        risk, fails, repair = risk + p["annual_loss"] * yrs, fails + p["annual_failures"] * yrs, repair + p["annual_repair"] * yrs
        eq += p["cost"] if p["equity"] else 0
        t = by_type.setdefault(p["project_type"], {"projects": 0, "cost": 0.0, "assets": 0})
        t["projects"], t["cost"], t["assets"] = t["projects"] + 1, t["cost"] + p["cost"], t["assets"] + len(p["assets"])
    pairs = dig_once_pairs(projects)
    conflicts = len({r for r, w in pairs if r in selection and w in selection and selection[w] > selection[r]})
    together = {r for r, w in pairs if r in selection and w in selection and selection[w] == selection[r]}
    for r in together:
        spend[selection[r] - 1] -= SHARED_TRENCH * projects[r]["cost"]
    saved = sum(SHARED_TRENCH * projects[r]["cost"] for r in together)
    total = sum(spend)
    return {"projects": len(selection), "assets_treated": sum(len(projects[i]["assets"]) for i in selection), "spend_by_year": [round(s) for s in spend], "total_spend": round(total), "budget": round(sum(budgets)),
            "expected_loss_avoided": round(risk), "failures_avoided": round(fails, 1), "emergency_repair_avoided": round(repair), "risk_reduction_per_dollar": round(risk / total, 3) if total else 0.0,
            "equity_share_of_spend": round(eq / total, 4) if total else 0.0, "dig_once_conflicts": conflicts, "roads_resurfaced_with_their_main": len(together), "shared_trench_saving": round(saved), "window_years": WINDOW,
            "by_type": [{"project_type": k, **{kk: round(vv) for kk, vv in v.items()}} for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]["cost"])]}
