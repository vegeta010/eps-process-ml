# EPS Manufacturing Analytics — Workspace Rules

## Environment & Execution
- Always run scripts with `uv run python src/<script>.py`. Never use global `pip`.
- Use `polars` (with `fastexcel` default engine, falling back to `openpyxl`) for Excel I/O and joins, and save cleaned tables as Parquet in `data/processed/`.
- Keep configuration (sheet headers, join keys, feature roles, safety bounds, grade specs) in `config/process_config.yaml` rather than hardcoding them in scripts.

## Data Privacy & Safe Inspection
- Read `data/schema.json`, `data/quality_summary.json`, and `config/process_config.yaml` to understand the dataset structure.
- **Never** read files in `data/raw/`, `data/processed/`, `models/`, or `outputs/` directly into AI context, and **never** print raw batch rows or proprietary numeric values to stdout.
- Keep `data/raw/`, `data/processed/`, `models/`, and `outputs/` excluded via `.gitignore` and `.geminiignore`.

## Process Modeling Guardrails
1. **No Target Leakage:** Strictly exclude downstream or post-stage measurements when predicting an upstream or total-cycle KPI (e.g., never use final QC moisture or post-cooling duration to predict polymerization stage time).
2. **Chronological Validation & In-Fold Preprocessing:** Manufacturing batches drift over time (ambient temp, resin lots, reactor fouling).
   - Carve out the latest ~20% chronological batches as an untouched holdout test set.
   - Use `TimeSeriesSplit` CV only on the earlier training portion (never random K-fold).
   - Fit all imputers, encoders, and scalers strictly inside each training fold.
3. **Baselines & Slice Evaluation:** Always benchmark LightGBM/XGBoost against a naive rolling baseline (e.g., recent grade median) and a regularized linear baseline (Ridge). Report MAE and RMSE both overall and sliced by Grade and Reactor, along with residual drift over time.
4. **4-Way Feature Classification (`config/process_config.yaml`):** Tag every column into one of four roles:
   - `recipe_controllable`: pre-batch recipe dosages, wax/initiator quantities, initial temperature/pressure setpoints, planned hold times (eligible for Optuna).
   - `in_batch_interventions`: mid-batch operator adjustments (often confounded with batch upsets; inspect separately, never optimize blindly).
   - `context`: raw material lot, reactor ID, ambient/cooling water temp, shift, target bead grade.
   - `downstream_leakage`: post-stage or post-KPI measurements (strictly excluded from features).
5. **Safety-Constrained Optimization:**
   - Optimize only `recipe_controllable` levers using a block-bootstrap LightGBM ensemble's risk-adjusted objective (mean + uncertainty bound), requiring worst-case predicted QC metrics to remain within spec.
   - Enforce marginal 5th–95th percentile operating limits, a **joint historical-envelope OOD constraint** per grade (e.g., k-NN / Mahalanobis distance to historical safe runs), and explicit engineering/chemistry ratio constraints from `config/process_config.yaml`.
   - Flag any extrapolated or near-boundary trial recipe for engineering review.
6. **Reproducible Outputs:** Save charts to `outputs/charts/`, serialized ensembles/encoders to `models/`, and formatted Excel reports to `outputs/reports/*.xlsx` using `xlsxwriter`.
