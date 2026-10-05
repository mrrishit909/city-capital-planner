-- Domain model. Names follow the blueprint's persistence model; additions are marked (+).
-- No PostGIS: `geom geography` is replaced by lon/lat, a GeoJSON geometry and projected metres (x_m, y_m). See README.

CREATE TABLE asset_classes (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, name text NOT NULL, default_life_years numeric NOT NULL, failure_model_key text NOT NULL, UNIQUE (tenant_id, name));
SELECT enable_tenant_rls('asset_classes');

CREATE TABLE infrastructure_assets (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, asset_class_id uuid NOT NULL REFERENCES asset_classes, external_id text NOT NULL, installed_on date NOT NULL, material text NOT NULL,
  condition_score numeric, criticality numeric NOT NULL, attributes jsonb NOT NULL,
  lon double precision NOT NULL, lat double precision NOT NULL, geometry jsonb NOT NULL, x_m real NOT NULL, y_m real NOT NULL, district text NOT NULL,      -- (+) in place of geom
  UNIQUE (tenant_id, external_id));
CREATE INDEX assets_place ON infrastructure_assets (tenant_id, x_m, y_m);
CREATE INDEX assets_class ON infrastructure_assets (tenant_id, asset_class_id);
SELECT enable_tenant_rls('infrastructure_assets');

CREATE TABLE inspections (id uuid PRIMARY KEY, asset_id uuid NOT NULL REFERENCES infrastructure_assets ON DELETE CASCADE, inspected_at timestamptz NOT NULL, inspector_id uuid, condition_score numeric NOT NULL, observations jsonb NOT NULL);
CREATE INDEX inspections_asset ON inspections (asset_id, inspected_at DESC);
CREATE TABLE inspection_media (id uuid PRIMARY KEY, inspection_id uuid NOT NULL REFERENCES inspections ON DELETE CASCADE, object_uri text NOT NULL, media_type text NOT NULL, lon double precision, lat double precision);      -- not used in this slice
CREATE TABLE failures (id uuid PRIMARY KEY, asset_id uuid NOT NULL REFERENCES infrastructure_assets ON DELETE CASCADE, failed_at timestamptz NOT NULL, failure_mode text NOT NULL, repair_cost numeric NOT NULL, service_impact jsonb NOT NULL,
  x_m real NOT NULL, y_m real NOT NULL);                                                 -- (+) copied from the asset so "breaks near here" needs no join
CREATE INDEX failures_asset ON failures (asset_id, failed_at);
CREATE INDEX failures_place ON failures (x_m, y_m);
CREATE TABLE sensor_observations (asset_id uuid REFERENCES infrastructure_assets ON DELETE CASCADE, ts timestamptz, metric text, value numeric NOT NULL, unit text, PRIMARY KEY (asset_id, ts, metric));      -- not used in this slice

CREATE TABLE complaints (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, submitted_at timestamptz NOT NULL, category text NOT NULL, description text NOT NULL, lon double precision NOT NULL, lat double precision NOT NULL,
  x_m real NOT NULL, y_m real NOT NULL, cluster_id uuid);
CREATE INDEX complaints_recent ON complaints (tenant_id, category, submitted_at);
SELECT enable_tenant_rls('complaints');
-- (+) one row per detected cluster
CREATE TABLE complaint_clusters (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, category text NOT NULL, lon double precision NOT NULL, lat double precision NOT NULL, x_m real NOT NULL, y_m real NOT NULL,
  complaints int NOT NULL, last_30_days int NOT NULL, radius_m real NOT NULL, first_at timestamptz NOT NULL, last_at timestamptz NOT NULL, sample text NOT NULL, detector text NOT NULL);
SELECT enable_tenant_rls('complaint_clusters');

CREATE TABLE risk_scores (id uuid PRIMARY KEY, asset_id uuid NOT NULL REFERENCES infrastructure_assets ON DELETE CASCADE, as_of date NOT NULL, horizon_years int NOT NULL, failure_probability numeric NOT NULL, consequence numeric NOT NULL,
  expected_loss numeric NOT NULL, model_version text NOT NULL,
  repair_cost numeric NOT NULL, age_only_probability numeric NOT NULL, features double precision[] NOT NULL,      -- (+) emergency repair part of the consequence; the baseline's answer; the exact inputs the model saw
  UNIQUE (asset_id, as_of, horizon_years));
CREATE INDEX risk_loss ON risk_scores (expected_loss DESC);

CREATE TABLE capital_projects (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, name text NOT NULL, project_type text NOT NULL, estimated_cost numeric NOT NULL, start_year int, end_year int, status text NOT NULL,
  key text NOT NULL, details jsonb NOT NULL, UNIQUE (tenant_id, key));                   -- (+) stable key; the numbers the optimizer uses
SELECT enable_tenant_rls('capital_projects');
CREATE TABLE project_assets (project_id uuid REFERENCES capital_projects ON DELETE CASCADE, asset_id uuid REFERENCES infrastructure_assets ON DELETE CASCADE, treatment text NOT NULL, risk_reduction numeric NOT NULL, PRIMARY KEY (project_id, asset_id));

CREATE TABLE planning_scenarios (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, name text NOT NULL, annual_budgets jsonb NOT NULL, constraints jsonb NOT NULL,
  outcomes jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now());               -- (+)
SELECT enable_tenant_rls('planning_scenarios');
-- (+) which projects a scenario funds, in which year, under which method (optimized, worst_first)
CREATE TABLE scenario_projects (scenario_id uuid REFERENCES planning_scenarios ON DELETE CASCADE, project_id uuid REFERENCES capital_projects ON DELETE CASCADE, method text NOT NULL, start_year int NOT NULL,
  PRIMARY KEY (scenario_id, project_id, method));
