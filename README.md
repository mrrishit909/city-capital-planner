# Smart City Infrastructure Failure Prediction & Capital Planning Platform

For a city with 100,000 pipes, roads, drains, lights, signals and buildings and money for a small part of what needs fixing:
predicts which assets will fail in the next five years, prices what each failure would cost, shows the evidence, and builds a
multi-year capital plan that buys the most risk reduction the budget allows.

Built from blueprint 10 of an "Enterprise SaaS + AI" build book as a **vertical slice**: the demo scenario end to end, with the
platform parts real and the rest listed under [Not built](#not-built-and-why).

**The city, its assets, its failures and its residents' reports are all synthetic. Costs come from simple invented tables.**

## Run it

```bash
docker compose up --build        # migrates, builds the city, trains the model, scores every asset; serves http://localhost:8110/ui/
docker compose run --rm test     # 28 tests against a throwaway database (about 40 s; they load the full city)
```

Open http://localhost:8110/ui/ and press **Run all steps**, or `make bootstrap demo`. API docs at `/docs`.
Demo tokens (local only): `acme-planner-demo`, `acme-viewer-demo`, `acme-admin-demo`.

## The demo, step by step

1. The citywide risk map from four map tiles: 100,000 assets, about 3,461 failures expected a year, $595M of expected loss over five years.
2. The water main with the highest expected loss: a 600 mm cast-iron main laid in 1916. The model says 89% chance of a break within five years; age alone says 17%; a typical main is at 6%. The evidence: an inspection score of 10 out of 100, two of its own breaks in five years, 151 failures nearby.
3. Within 400 m: 538 failures in ten years, 0.88 breaks per main against 0.17 citywide, and a cluster of 241 leak reports, 92 of them in the last 30 days.
4. The backlog: 3,946 candidate projects costing $1.60B. A budget of $30M a year for five years covers 9.4% of it.
5. The optimizer makes 19,730 yes / no decisions in about 5 seconds and funds 213 projects: $203M of expected loss avoided over ten years, 62% of spend in lower-income districts, 37 roads resurfaced together with the main beneath them.
6. Cut the budget 20%: 64 projects drop out, 658 more failures and $28M more loss are expected over ten years, against $30M saved.
7. Same budget spent worst-condition-first: $55M of loss avoided. The optimized plan avoids 3.7 times as much per dollar.

## Architecture

```mermaid
flowchart LR
  UI[Web UI] --> API
  subgraph API[FastAPI monolith]
    GI[gis-ingestion<br/>GeoJSON import, scored on arrival]
    AR[asset-registry]
    IS[inspection-service<br/>re-scores the asset]
    FM[failure-model + risk-engine]
    CI[complaint-intelligence<br/>keyword topics + DBSCAN]
    MA[map-api<br/>JSON tiles]
  end
  subgraph W[worker]
    CO[capital-optimizer<br/>CP-SAT]
  end
  API -->|tenant tx, RLS| PG[(PostgreSQL 16)]
  API -->|job queue| W --> PG
  FM -. one model per tenant .-> REG[(model registry)]
```

| Piece | How it works |
|---|---|
| Failure model | One gradient-boosted classifier across asset classes. Features: age, age against the material's life, material, diameter, soil, flood zone, traffic, criticality, the asset's failures in the last five years, failures within about 225 m, last inspection score. Trained on the city as of 2021 (features 2016-2020, label 2021-2025); scoring today uses 2021-2025 the same way. One model per tenant: a city's history never trains another city's model. |
| Baseline | Failure rate by age decile, per class. Roughly what an age-based replacement policy assumes. Stored beside every score. |
| Risk | Probability x consequence. Consequence is emergency repair cost plus service and disruption cost from tables by class, size, traffic and criticality. It is not learned. |
| Evidence | For one asset, each feature is set to what is typical for its class and the probability is recomputed; the change is that feature's effect. Plus the asset's own failures and inspections, and observed break rates by age for its material. |
| Complaints | Topic from keywords; DBSCAN over the last 90 days of one topic (6 or more reports within 110 m). Not an input to the failure model, shown as separate evidence. |
| Candidate projects | The riskiest quarter of mains, road segments and drains, bundled by 300 m block; the riskiest 5% of signals and facilities singly; relining as a cheaper, less effective alternative for every main bundle. |
| Capital optimizer | CP-SAT, one yes / no per project and year. Maximise expected loss avoided over a ten-year window. Constraints: each year's budget; one treatment per bundle; a minimum share of spend in lower-income districts; a main is never laid after the road above it is resurfaced; doing both in one year saves 30% of the resurfacing cost. |
| Map tiles | `/v1/map/tiles/{z}/{x}/{y}` on the standard web-mercator grid. Zoom 10-14 returns blocks of summed expected loss; 15+ returns single assets with geometry. |
| Platform | Row-level security per tenant, Postgres job queue for the plan solve, idempotency keys, hash-chained audit log, `/metrics`, RFC 7807 errors. |

## Data model

`migrations/002_city.sql` follows the blueprint (asset_classes, infrastructure_assets, inspections, inspection_media, failures,
sensor_observations, complaints, risk_scores, capital_projects, project_assets, planning_scenarios); additions are marked `(+)`.
The one deliberate departure: **no PostGIS**. `geom geography` is replaced by lon/lat, a GeoJSON geometry and projected metres
with a plain index, which is enough for one city's radius and tile queries and keeps the stock `postgres:16` image.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/assets:import` | Import a GeoJSON asset inventory (upsert by external id, scored on arrival) |
| GET | `/v1/assets/{id}/risk` | Failure probability, consequence and evidence |
| POST | `/v1/inspections` | Record a field inspection; re-scores the asset |
| GET | `/v1/complaints/clusters` | Emerging geospatial complaint clusters |
| POST | `/v1/plans:optimize` | 202 + job: capital plan under annual budgets |
| GET | `/v1/plans/{id}/outcomes` | Expected failures, cost and risk reduction; baselines; comparison with another plan |
| GET | `/v1/map/tiles/{z}/{x}/{y}` | Risk-weighted tiles (JSON) |
| GET | `/v1/risk/summary` · `/v1/assets` · `/v1/assets/{id}/nearby` · `/v1/projects/summary` | (+) Overview, ranking, surroundings, backlog |

`POST /v1/inspection-media:analyze` from the blueprint is not implemented (see Not built). Contract: [`docs/openapi.json`](docs/openapi.json).

## Measured

[`docs/evaluation.md`](docs/evaluation.md) (`python -m cc.evaluate`) and [`docs/performance.md`](docs/performance.md).
The simulator also rolls 2026-2030 forward. Those years are never stored; they are the answer key.

| Component | Result | Baseline |
|---|---|---|
| Five-year failure model, held-out assets (AUC / average precision) | 0.797 / 0.460 | age only: 0.751 / 0.321 |
| Same model scored today against simulated 2026-2030 | 0.804 / 0.506 | age only: 0.753 / 0.345 |
| Failure rate among the riskiest 5% (2026-2030) | 70.5% | age only: 56.8%; all assets: 12.2% |
| Expected failures a year, citywide | 3,461 predicted | 3,535 then simulated |
| Capital plan, loss avoided per dollar, scored by the simulator's true hazard | 1.43 | worst-first: 0.36; greedy by ratio: 1.36 |
| Mains near a leak-report cluster that broke within two years | 8.7% | other mains: 2.4% (planted link) |

Two honest readings. First, almost all of the gain over worst-first comes from weighing consequence at all: a simple greedy
ranking by loss avoided per dollar gets within about 5% of the solver, whose own contribution is mainly coordinating roads with
the mains under them. Second, the model's edge over age is real but modest (0.80 against 0.75) because failure here is mostly
chance; the hidden causes are visible only through inspection scores and earlier failures.

## The hardest tradeoff

What to count as the benefit of a project. A replaced main is safer for eighty years, but a plan has to be scored over some
window, and the choice of window decides the plan. With a five-year window nothing is worth doing in year five and large
replacements never pay; with a very long window everything pays and the ranking flattens toward cost. This build counts ten years
from the plan's start, with today's failure rates held flat. Under that choice relining (45% of the cost, 60% of the benefit) beats
full replacement almost everywhere, and a 20% budget cut looks nearly free: it saves $30M and gives up $28M of expected loss inside
the window. Both conclusions are artefacts of the window as much as facts about the city, because failure rates in this city are
rising and relined pipes do not last as long as new ones. The honest position is that the window is a policy input: it is one
constant (`WINDOW` in `cc/planner.py`), the outcomes endpoint states it with every number, and the right next step is a proper
life-cycle cost with deterioration curves rather than a cleverer solver.

## Threat model (summary)

| Threat | Mitigation here | Gap |
|---|---|---|
| One city seeing another's assets, risks or plans | Row-level security on assets, classes, complaints, clusters, projects and scenarios; inspections, failures and scores are reached only through assets; tested with a second tenant on every endpoint | Child tables rely on the join |
| One city's history training another's model | A separate model per tenant in the registry, loaded by tenant id | No shared model with privacy guarantees |
| Malformed or hostile imports | Schema validation, whitelisted classes and materials, bounds check against the service area, 2,000-feature cap, all-or-nothing transaction (tested, including SQL text in a geometry) | No file upload scanning; GeoJSON body only |
| Injection through sort and filter parameters | Sort column from a fixed map (anything else is 422); filters are bound parameters (tested) | |
| A plan nobody can account for | Each plan stores its budgets, constraints, solver version, status and both baselines; plan runs, imports and inspections are audited in a hash chain | No external anchor |
| Pickled model artifact | Written and read only by this service from its own database | Pickle is unsafe if the registry were writable by others |

## Not built, and why

- **Computer vision for road and sidewalk defects** (`/v1/inspection-media:analyze`): not started. The `inspection_media` table exists and is empty.
- **PostGIS, shapefile / WMS import, binary vector tiles**: plain columns, GeoJSON in the request body and JSON tiles stand in.
- **Survival models** (Kaplan-Meier, Weibull, Cox): a five-year classifier is used; the "rate by age" chart is an observed rate, not a fitted survival curve.
- **Sensor data, weather and traffic feeds**: the `sensor_observations` table exists and is empty; soil, flood and traffic are static attributes.
- **A language model for complaints**: topics come from keywords, which fit the synthetic phrase bank.
- **Deterioration over the planning window, life-cycle cost, project dependencies beyond dig-once, crew capacity**: see the tradeoff above.
- **Re-planning when a single score changes**: an inspection re-scores its asset at once, but candidate projects keep the risk they were built with.
- **Kafka, Redis, OpenTelemetry, Grafana, Terraform, CI, SSO, a Next.js front end**: not needed to prove the slice; no cloud account used.

## Commercial sketch

Buyer: municipalities, utilities, transportation agencies and the engineering firms that advise them. Pricing shape from the
blueprint: annual subscription by asset count or population, an implementation and data-integration fee, the planning-scenario
module as an add-on. The UI's "What is it worth?" panel takes the gap against a worst-first plan, discounts it to an assumed 25%,
and sets it against an assumed subscription.

## Layout

```
core/        platform kit: db + RLS, jobs, audit chain, HTTP, scenario runner, load test
cc/          world (synthetic city), model (failure model, baseline, evidence), complaints, planner (candidates, CP-SAT plan, baselines), api, seed, evaluate
migrations/  forward-only SQL          web/   UI, scenario.json, demo.json (recorded run)
tests/       28 tests                  docs/  evaluation.md, performance.md, openapi.json
```
