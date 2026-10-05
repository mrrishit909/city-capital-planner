# Performance

Docker stack (one uvicorn process, one worker, Postgres 16) after the demo: 100,000 assets with a risk score each,
250,232 inspections, 22,237 failures, 19,802 complaints, 3,946 candidate projects, two tenants.
Reproduce with `make demo && make load-test`.

## Reads: a citywide map tile (zoom 12), a closer tile (zoom 14), the 20 riskiest water mains, leak clusters (in rotation), closed loop, 10 s per level

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 565 | 56.4 req/s | 10.8 ms | 45.4 ms | 55.0 ms | 0.00% |
| 8 | 1984 | 197.8 req/s | 25.3 ms | 93.1 ms | 107.3 ms | 0.00% |
| 32 | 1976 | 195.5 req/s | 122.9 ms | 185.0 ms | 216.3 ms | 0.00% |

Hardware: arm64, 12 cores, client and server on the same machine. Target: p95 under 750 ms for interactive reads: met.

A zoom-12 tile covers a quarter of the city, so it aggregates about 25,000 assets into 625 blocks in SQL on every request
(about 45 ms); nothing is cached or pre-rendered. Tiles are JSON, not binary vector tiles.

## Slower single requests (measured once each in the demo)

| Request | Time | Why |
|---|---|---|
| `GET /v1/risk/summary` | 371 ms | three aggregates over all 100,000 scores |
| `GET /v1/plans/{id}/outcomes` | 280 ms | citywide totals recomputed, plus the plan's projects |
| `GET /v1/projects/summary` | 159 ms | aggregates over candidates and all scores |
| `GET /v1/assets/{id}/risk` | 114 ms | about a dozen model predictions for the evidence, plus a rank among 30,000 mains |
| `GET /v1/assets/{id}/nearby` | 48 ms | radius queries on a plain (x, y) index |

The three summaries would be the first things to cache or materialise; they only change when scores do.

## Compute

| Work | Time |
|---|---|
| Capital plan: 3,946 projects x 5 years = 19,730 yes / no decisions, CP-SAT, stops within 0.2% of the proven bound | 3.3 s on the host, 5.5 s in Docker |
| Train the failure model (gradient boosting, about 71,000 assets) and the age-only baseline | about 1 s |
| Seed everything: build the city, train, score 100,000 assets, cluster complaints, build projects, load both tenants | about 18 s |
| Import with scoring on arrival | about 7 ms per asset |

Not measured: more than one city of this size, real GIS files (shapefiles, large GeoJSON), or map tiles under many concurrent users.
