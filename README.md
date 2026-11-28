# EPS Process ML

Local, privacy-preserving analytics, root-cause modeling, and safety-constrained setpoint optimization for Expandable Polystyrene (EPS) batch manufacturing.

## Quickstart

1. Drop raw plant workbooks (`.xlsx`, `.xlsm`, `.xls`, `.xlsb`) into `data/raw/` (gitignored & AI-ignored).
2. Generate the safe structural schema:
   ```bash
   uv run python src/01_profile_excel.py
   ```
3. Review `data/schema.json` and fill in `config/process_config.yaml` (join keys, header/unit rows, 4-way feature roles, grade specs, and safety limits).
4. Proceed with Stages 2–5 (`02_build_master.py`, `02b_trends.py`, `03_train_shap.py`, `04_optimize_setpoints.py`) following the rules in `AGENTS.md`.
