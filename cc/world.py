"""Deterministic synthetic city: 100,000 infrastructure assets, ten years of failures and inspections, a year of 311 complaints,
and (for evaluation only) the five years that have not happened yet.

Everything is invented; the city, "Riverton", sits on a made-up spot chosen so it exactly fills four zoom-12 map tiles.
`build()` is pure and vectorised, so the seed, the evaluation and the tests share one world.
Failures come from a hazard the models never see: age against material life, soil, flooding, traffic, a hidden per-asset
frailty, earlier failures, and a few "trouble zones".
"""
import datetime
import functools
import math

import numpy as np

TILE_Z, TILE_X0, TILE_Y0 = 12, 930, 1560                 # the city covers tiles x 930-931, y 1560-1561
TODAY = datetime.date(2026, 1, 1)
YEARS = list(range(2016, 2026))                          # ten years of history
FUTURE = 5
SIZE_M = 15_000.0
CLASSES = {                                              # name: (share of assets, default life, base annual hazard, materials [(name, life, from, to)])
    "water_main": (0.30, 90, 0.011, [("cast_iron", 85, 1900, 1968), ("asbestos_cement", 65, 1950, 1982), ("ductile_iron", 100, 1966, 2005), ("pvc", 110, 1985, 2026)]),
    "road_segment": (0.30, 25, 0.030, [("asphalt", 22, 1900, 2026), ("concrete", 40, 1900, 2026)]),
    "storm_drain": (0.15, 70, 0.008, [("clay", 60, 1900, 1975), ("concrete", 80, 1950, 2026), ("hdpe", 100, 1990, 2026)]),
    "street_light": (0.15, 30, 0.020, [("steel_pole", 30, 1900, 2026), ("aluminum_pole", 40, 1980, 2026)]),
    "traffic_signal": (0.06, 25, 0.025, [("standard", 25, 1900, 2026)]),
    "facility": (0.04, 60, 0.010, [("masonry", 60, 1900, 2026), ("steel_frame", 70, 1950, 2026)]),
}
NAMES = list(CLASSES)
DISTRICTS = ["Old Town", "Riverside", "Millbrook", "Northgate", "Foundry", "Harbor Flats", "Eastfield", "Cedar Heights", "Southbank", "Union Yard", "Lakeview", "Greenmount", "Westmoor", "Fairlawn", "Orchard Park", "Summit"]
EQUITY = {0, 1, 4, 5, 8, 9}                              # lower-income districts, where the plan must spend a fair share
COMPLAINTS = {"water_leak": ["water bubbling up through the pavement", "leak in the street, water running to the drain", "wet patch on the road that never dries", "low water pressure since this morning", "water coming out near the curb"],
              "pothole": ["large pothole in the right lane", "pothole damaged my tire", "road surface breaking up", "deep hole near the intersection"],
              "streetlight": ["street light out for a week", "light flickering all night", "dark stretch, lamp not working"],
              "flooding": ["drain blocked, street floods when it rains", "standing water at the corner", "storm drain overflowing"],
              "signal": ["traffic signal stuck on red", "signal flashing, not cycling"],
              "other": ["graffiti on the underpass", "overgrown trees blocking the sidewalk", "illegal dumping behind the lot", "noise from construction at night"]}


def tile_bounds(z, x, y):
    """(west, south, east, north) of a web-mercator tile in degrees."""
    n = 2 ** z
    lat = lambda t: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * t / n))))      # noqa: E731
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


WEST, _, _, NORTH = tile_bounds(TILE_Z, TILE_X0, TILE_Y0)
_, SOUTH, EAST, _ = tile_bounds(TILE_Z, TILE_X0 + 1, TILE_Y0 + 1)
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians((NORTH + SOUTH) / 2))


def to_lonlat(x, y):
    """City metres (origin at the south-west corner) -> degrees."""
    return WEST + np.asarray(x) / SIZE_M * (EAST - WEST), SOUTH + np.asarray(y) / SIZE_M * (NORTH - SOUTH)


def metres(lon, lat):
    return (np.asarray(lon) - WEST) / (EAST - WEST) * SIZE_M, (np.asarray(lat) - SOUTH) / (NORTH - SOUTH) * SIZE_M


def hazard(a, year, prior):
    """Annual failure probability of every asset in a calendar year. `prior` = failures so far (state dependence)."""
    age = np.maximum(0, year - a["installed"])
    wear = (age / a["life"]) ** 2.4
    metal = np.isin(a["material"], ["cast_iron", "ductile_iron", "steel_pole", "steel_frame"])
    h = a["base"] * (0.25 + wear) * (1 + 1.6 * a["soil"] * metal) * (1 + 0.7 * a["flood"] * (a["cls"] != 3)) * (1 + 0.9 * a["traffic"] * np.isin(a["cls"], [1, 4]))
    return np.clip(h * a["frailty"] * a["zone"] * (1 + 0.45 * np.minimum(prior, 3)), 0, 0.6)


@functools.lru_cache(maxsize=2)
def build(seed=10, n=100_000):
    rng = np.random.default_rng(seed)
    cls = rng.choice(len(NAMES), n, p=[CLASSES[k][0] for k in NAMES])
    # position: two thirds of assets within the denser, older core; everything sits on a 150 m street grid
    core = rng.random(n) < 0.6
    x = np.where(core, rng.normal(0.5, 0.17, n), rng.random(n)).clip(0.005, 0.995) * SIZE_M
    y = np.where(core, rng.normal(0.5, 0.17, n), rng.random(n)).clip(0.005, 0.995) * SIZE_M
    horiz = rng.random(n) < 0.5
    x = np.where(horiz, x, np.round(x / 150) * 150).clip(50, SIZE_M - 50)
    y = np.where(horiz, np.round(y / 150) * 150, y).clip(50, SIZE_M - 50)
    length = np.where(np.isin(cls, [0, 1, 2]), rng.uniform(60, 140, n), 0.0)
    r = np.hypot(x - SIZE_M / 2, y - SIZE_M / 2) / (SIZE_M / 2)                          # 0 at the centre
    district = (np.minimum(3, (y / SIZE_M * 4).astype(int)) * 4 + np.minimum(3, (x / SIZE_M * 4).astype(int)))
    river = np.abs(y - (0.35 * SIZE_M + 0.3 * x + 600 * np.sin(x / 1500))) < 260          # a band crossing the city: the flood zone
    d_soil = rng.uniform(0.1, 0.9, 16)
    soil = np.clip(d_soil[district] + rng.normal(0, 0.12, n), 0, 1)
    traffic = np.clip(0.75 - 0.6 * r + rng.normal(0, 0.18, n), 0, 1)
    built = np.clip(1925 + 70 * r + rng.normal(0, 14, n), 1900, 2024).astype(int)        # the centre was built first
    installed, material, life = built.copy(), np.empty(n, dtype=object), np.zeros(n)
    for ci, k in enumerate(NAMES):
        mats = CLASSES[k][3]
        idx = np.where(cls == ci)[0]
        if k in ("road_segment", "street_light", "traffic_signal"):                      # short-lived assets have been renewed since the street was built
            installed[idx] = np.clip(2025 - rng.exponential(CLASSES[k][1] * 0.55, len(idx)), built[idx], 2025).astype(int)
        for i in idx:
            ok = [m for m in mats if m[2] <= installed[i] <= m[3]] or [mats[-1]]
            m = ok[rng.integers(len(ok))]
            material[i], life[i] = m[0], m[1]
    diameter = np.where(cls == 0, rng.choice([150, 200, 300, 400, 600], n, p=[0.42, 0.28, 0.17, 0.09, 0.04]), 0)
    zones = [(rng.uniform(0.2, 0.8) * SIZE_M, rng.uniform(0.2, 0.8) * SIZE_M, rng.uniform(350, 600)) for _ in range(6)]      # trouble zones: bad backfill, stray current, a failing pressure valve
    zone = np.ones(n)
    for zx, zy, zr in zones:
        zone = np.where((np.hypot(x - zx, y - zy) < zr) & np.isin(cls, [0, 1, 2]), 3.2, zone)
    a = {"n": n, "cls": cls, "x": x, "y": y, "horiz": horiz, "length": length, "district": district, "flood": river.astype(float), "soil": soil, "traffic": traffic, "installed": installed, "material": material,
         "life": life, "diameter": diameter, "base": np.array([CLASSES[k][2] for k in NAMES])[cls], "frailty": rng.lognormal(-0.18, 0.6, n), "zone": zone, "zones": zones, "seed": seed}
    a["criticality"] = np.clip(np.round(1 + 2.2 * traffic + (diameter >= 400) * 1.5 + (cls == 5) * 1.5 + rng.normal(0, 0.5, n)), 1, 5).astype(int)

    # ---- ten years of history, then five years of future (the future is never loaded anywhere; evaluation only)
    fails = np.zeros((len(YEARS) + FUTURE, n), dtype=bool)
    prior = np.zeros(n)
    winter = rng.uniform(0.85, 1.25, len(YEARS) + FUTURE)
    exists = lambda yr: installed <= yr      # noqa: E731
    for t in range(len(YEARS) + FUTURE):
        yr = YEARS[0] + t
        fails[t] = (rng.random(n) < hazard(a, yr, prior) * winter[t]) & exists(yr)
        prior += fails[t]
    a["fails"], a["winter"] = fails, winter
    # inspections: every asset about every three years; the score reads the hidden frailty and the wear, with noise
    insp = []
    phase = rng.integers(0, 3, n)
    for t, yr in enumerate(YEARS):
        due = ((t + phase) % 3 == 0) & exists(yr) & (rng.random(n) < 0.85)
        idx = np.where(due)[0]
        wear = (np.maximum(0, yr - installed[idx]) / life[idx])
        score = np.clip(100 - 38 * wear - 14 * np.log(a["frailty"][idx] * zone[idx]) - 6 * fails[:t, idx].sum(0) + rng.normal(0, 7, len(idx)), 1, 100)
        insp.append((np.full(len(idx), yr), idx, np.round(score, 1)))
    a["inspections"] = tuple(np.concatenate(c) for c in zip(*insp))                     # (year, asset index, score)

    # ---- a year of 311 complaints: background noise everywhere, plus leaks reported around mains that are about to break
    cats = list(COMPLAINTS)
    m = max(200, n // 6)
    cx, cy = rng.random(m) * SIZE_M, rng.random(m) * SIZE_M
    cat = rng.choice(len(cats), m, p=[0.08, 0.3, 0.2, 0.1, 0.07, 0.25])
    day = rng.integers(0, 365, m)
    soon = np.where((cls == 0) & (fails[len(YEARS):len(YEARS) + 2].any(0) | (hazard(a, 2026, prior - fails[len(YEARS):].sum(0)) > 0.12)))[0]
    soon = soon[rng.random(len(soon)) < 0.5]
    k = rng.integers(2, 7, len(soon))
    lx = np.repeat(x[soon], k) + rng.normal(0, 45, k.sum())
    ly = np.repeat(y[soon], k) + rng.normal(0, 45, k.sum())
    a["complaints"] = {"x": np.concatenate([cx, lx]).clip(0, SIZE_M), "y": np.concatenate([cy, ly]).clip(0, SIZE_M), "cat": np.concatenate([cat, np.zeros(k.sum(), dtype=int)]),
                       "day": np.concatenate([day, 365 - rng.integers(1, 75, k.sum())]), "text": rng.integers(0, 5, m + k.sum())}
    return a


def consequence(a):
    """Dollar consequence of one failure -> (emergency repair cost, service and disruption cost). Published engineering judgement, not learned."""
    cls, t, crit = a["cls"], a["traffic"], a["criticality"]
    repair = np.select([cls == 0, cls == 1, cls == 2, cls == 3, cls == 4, cls == 5], [9_000 + 70 * a["diameter"], 6_500 + 9_000 * t, 12_000 + 6_000 * a["flood"], 1_800, 9_500, 45_000])
    service = np.select([cls == 0, cls == 1, cls == 2, cls == 3, cls == 4, cls == 5],
                        [(a["diameter"] / 150) ** 1.6 * 30_000 + 70_000 * t + 60_000 * a["flood"], 14_000 * t, 25_000 * a["flood"] + 4_000, 600 + 1_500 * t, 22_000 * t, 60_000]) * (0.6 + 0.2 * crit)
    return np.round(repair.astype(float), 0), np.round(service, 0)


def replacement_cost(a):
    cls = a["cls"]
    return np.round(np.select([cls == 0, cls == 1, cls == 2, cls == 3, cls == 4, cls == 5],
                              [a["length"] * (650 + 3.2 * a["diameter"]), a["length"] * 520, a["length"] * 780, 6_500, 140_000, 900_000]), 0)


def geometry(a, i):
    """GeoJSON geometry of asset i: a street-aligned line for linear assets, a point otherwise."""
    if a["length"][i] > 0:
        dx, dy = (a["length"][i] / 2, 0) if a["horiz"][i] else (0, a["length"][i] / 2)
        (lo1, la1), (lo2, la2) = to_lonlat(a["x"][i] - dx, a["y"][i] - dy), to_lonlat(a["x"][i] + dx, a["y"][i] + dy)
        return {"type": "LineString", "coordinates": [[round(float(lo1), 6), round(float(la1), 6)], [round(float(lo2), 6), round(float(la2), 6)]]}
    lo, la = to_lonlat(a["x"][i], a["y"][i])
    return {"type": "Point", "coordinates": [round(float(lo), 6), round(float(la), 6)]}


if __name__ == "__main__":
    import time
    t = time.time()
    a = build()
    H = len(YEARS)
    print(f"{time.time() - t:.1f}s", {k: int((a['cls'] == i).sum()) for i, k in enumerate(NAMES)})
    print("failures per year (history):", a["fails"][:H].sum(1).tolist(), "future:", a["fails"][H:].sum(1).tolist())
    for i, k in enumerate(NAMES):
        m = a["cls"] == i
        print(f"  {k:15} 5y fail share (2021-25): {a['fails'][5:10, m].any(0).mean():.3f}   future: {a['fails'][H:, m].any(0).mean():.3f}")
    print("inspections", len(a["inspections"][0]), "complaints", len(a["complaints"]["x"]), "leak reports", int((a["complaints"]["cat"] == 0).sum()))
    rep, svc = consequence(a)
    print("consequence mean by class", [int((rep + svc)[a["cls"] == i].mean()) for i in range(6)], "replacement total $M", round(replacement_cost(a).sum() / 1e6))
    print(WEST, SOUTH, EAST, NORTH, M_PER_DEG_LON * (EAST - WEST), M_PER_DEG_LAT * (NORTH - SOUTH))
