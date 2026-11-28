# EPS Process ML

Local, privacy-preserving analytics, root-cause modeling, and safety-constrained setpoint optimization for Expandable Polystyrene (EPS) batch manufacturing.

## Pipeline Quickstart (Phases 1–5)

1. Drop raw plant workbooks (`.xlsx`, `.xlsm`, `.xls`, `.xlsb`) into `data/raw/` (gitignored & AI-ignored).
2. Run the end-to-end pipeline:
   ```bash
   uv run python src/01_profile_excel.py
   uv run python src/02_build_master.py
   uv run python src/02b_trends.py
   uv run python src/03_train_shap.py
   uv run python src/04_optimize_setpoints.py
   ```
3. Review `data/schema.json` and maintain sheet/column mappings, 4-way feature roles, and grade specs in `config/process_config.yaml` following `AGENTS.md`.

## Interactive Notebooks (`marimo` + `marimo-pair`)

Exploratory notebooks live in `notebooks/` (kept separate from `src/`):

- **Option A (Recommended — inside Antigravity CLI `agy`):**
  1. Run `/skills reload` and verify `marimo-pair` appears under `/skills`.
  2. Start a paired session:
     ```text
     /marimo-pair pair with me on notebooks/01_eps_audit.py
     ```
- **Option B (Manual launch):**
  ```bash
  uv run marimo edit notebooks/01_eps_audit.py
  ```
  Then choose **Actions → Pair an agent** in the marimo UI.
- **RAM tip:** In marimo **Settings**, set **SQL Output Type** to `native` or `polars`.
