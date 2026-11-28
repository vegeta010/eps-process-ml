import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import plotly.express as px
    import polars as pl

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_batches.parquet"
    return MASTER_PATH, mo, pl, px


@app.cell
def _(MASTER_PATH, mo, pl):
    master_df = pl.read_parquet(MASTER_PATH).with_columns(
        (
            pl.col("actual_cycle_min")
            - pl.col("stage_batch_holding_min").fill_null(0.0)
        ).alias("process_cycle_excl_holding_min")
    )

    preview_cols = [
        c
        for c in [
            "batch_start_time",
            "reactor_no",
            "beads_type",
            "final_cooling_mode",
            "actual_cycle_min",
            "process_cycle_excl_holding_min",
            "stage_bead_growth_hardening_min",
            "stage_final_cooling_min",
            "stage_batch_holding_min",
            "qc_mbs",
            "qc_yield_422",
            "lot_pentane_pct_mean",
            "lot_density_gpl_mean",
            "lot_rmtv_ppm_mean",
        ]
        if c in master_df.columns
    ]

    summary_banner = mo.md(
        f"""
        # EPS Process Audit — Live `marimo` Smoke Test
        - **Dataset:** `{MASTER_PATH.name}` (**{master_df.height:,} batches × {master_df.width} columns**)
        - **Privacy note:** Keep agent kernel inspections limited to schemas, `.describe()`, and aggregate SQL outputs.
        """
    )
    table_preview = mo.ui.table(
        master_df.select(preview_cols),
        page_size=12,
        selection=None,
        label="Master Batches Preview (Key Cycle & QC Columns)",
    )
    mo.vstack([summary_banner, table_preview])
    return (master_df,)


@app.cell
def _(master_df, mo):
    grade_reactor_summary = mo.sql(
        """
        SELECT
            beads_type AS grade,
            reactor_no AS reactor,
            COUNT(*) AS n_batches,
            ROUND(MEDIAN(actual_cycle_min), 1) AS median_actual_cycle_min,
            ROUND(MEDIAN(process_cycle_excl_holding_min), 1) AS median_process_cycle_min,
            ROUND(MEDIAN(stage_batch_holding_min), 1) AS median_holding_min,
            ROUND(QUANTILE_CONT(stage_batch_holding_min, 0.90), 1) AS p90_holding_min,
            ROUND(MEDIAN(qc_mbs), 3) AS median_mbs_mm,
            ROUND(MEDIAN(qc_yield_422), 1) AS median_yield_422_pct
        FROM master_df
        GROUP BY beads_type, reactor_no
        ORDER BY beads_type, reactor_no
        """
    )


@app.cell
def _(master_df, mo, pl, px):
    holding_df = (
        master_df.select(["stage_batch_holding_min", "final_cooling_mode", "reactor_no", "beads_type"])
        .filter(pl.col("stage_batch_holding_min").is_not_null())
        .with_columns(
            pl.col("final_cooling_mode").fill_null("Unknown").alias("final_cooling_mode")
        )
    )

    holding_fig = px.histogram(
        holding_df.to_pandas(),
        x="stage_batch_holding_min",
        color="final_cooling_mode",
        nbins=45,
        marginal="box",
        opacity=0.78,
        barmode="overlay",
        labels={
            "stage_batch_holding_min": "Batch Holding Time (minutes)",
            "final_cooling_mode": "Final Cooling Mode",
        },
        title="Batch Holding Time Distribution by Final Cooling Mode (47.9% of Total Cycle Variance)",
    )
    holding_fig.add_vline(
        x=70.0,
        line_dash="dash",
        line_color="#C53030",
        annotation_text="IQR High-Outlier Fence (70 min)",
        annotation_position="top right",
    )
    holding_fig.update_layout(height=480, legend_title_text="Cooling Mode")
    mo.ui.plotly(holding_fig)


@app.cell(hide_code=True)
def p6_controls(mo, pl):
    from pathlib import Path as _Path

    _OVERLAP_PATH = _Path(__file__).resolve().parent.parent / "data" / "processed" / "holding_overlap.parquet"
    overlap_df = pl.read_parquet(_OVERLAP_PATH)

    p6_reactor_filter = mo.ui.dropdown(
        options=["ALL", "R1", "R2", "R3", "R4"],
        value="ALL",
        label="Reactor Filter",
    )
    p6_cooling_filter = mo.ui.dropdown(
        options=["ALL", "Slurry Cooler", "Normal Pushing"],
        value="ALL",
        label="Cooling Mode",
    )
    p6_outlier_slider = mo.ui.slider(
        start=15,
        stop=180,
        step=5,
        value=70,
        label="High-Holding Threshold (min)",
    )

    _total_hrs = float(overlap_df["stage_batch_holding_min"].drop_nulls().sum() / 60.0)
    _header = mo.md(
        f"""
        ---
        ## Phase 6: Holding-Time, Washing-Kettle Overlap & Delay Root-Cause Explorer
        - **Total Holding Time Lost:** **{_total_hrs:.1f} reactor-hours** across {overlap_df["stage_batch_holding_min"].drop_nulls().len()} batches (2 Washing Kettles `WK -1` / `WK -2` serving 4 Reactors `R1–R4`, median WK residence **520.5 min ≈ 8.7 hrs**)
        - Use the interactive controls below to slice holding bottlenecks by Reactor, Cooling Mode, and Outlier Threshold.
        """
    )
    mo.vstack([_header, mo.hstack([p6_reactor_filter, p6_cooling_filter, p6_outlier_slider], justify="start", gap=2)])
    return overlap_df, p6_cooling_filter, p6_outlier_slider, p6_reactor_filter


@app.cell(hide_code=True)
def p6_root_cause_sql(
    mo,
    overlap_df,
    p6_cooling_filter,
    p6_outlier_slider,
    p6_reactor_filter,
    pl,
):
    _f = overlap_df.filter(pl.col("stage_batch_holding_min").is_not_null())
    if p6_reactor_filter.value != "ALL":
        _f = _f.filter(pl.col("reactor_no") == p6_reactor_filter.value)
    if p6_cooling_filter.value != "ALL":
        _f = _f.filter(pl.col("final_cooling_mode") == p6_cooling_filter.value)
    p6_filtered_df = _f
    _thresh = float(p6_outlier_slider.value)

    p6_root_cause_sql = mo.sql(
        f"""
        SELECT
            holding_comment_cat AS root_cause_category,
            COUNT(*) AS n_batches,
            ROUND(MEDIAN(stage_batch_holding_min), 1) AS median_holding_min,
            ROUND(AVG(stage_batch_holding_min), 1) AS mean_holding_min,
            ROUND(QUANTILE_CONT(stage_batch_holding_min, 0.90), 1) AS p90_holding_min,
            ROUND(SUM(stage_batch_holding_min) / 60.0, 1) AS total_holding_hours,
            ROUND(AVG(CASE WHEN stage_batch_holding_min > {_thresh} THEN 100.0 ELSE 0.0 END), 1) AS pct_above_thresh
        FROM p6_filtered_df
        GROUP BY holding_comment_cat
        ORDER BY total_holding_hours DESC
        """
    )
    return (p6_filtered_df,)


@app.cell(hide_code=True)
def p6_wk_overlap_sql(mo, p6_filtered_df, p6_outlier_slider):
    _thresh_val = float(p6_outlier_slider.value)
    p6_wk_overlap_sql = mo.sql(
        f"""
        SELECT
            wk_id_clean AS washing_kettle,
            final_cooling_mode AS cooling_mode,
            CASE WHEN assigned_wk_busy = 1 THEN 'Target WK Busy' ELSE 'Target WK Free' END AS wk_state_at_ready,
            COUNT(*) AS n_batches,
            ROUND(MEDIAN(stage_batch_holding_min), 1) AS median_holding_min,
            ROUND(AVG(stage_batch_holding_min), 1) AS mean_holding_min,
            ROUND(QUANTILE_CONT(stage_batch_holding_min, 0.90), 1) AS p90_holding_min,
            ROUND(SUM(stage_batch_holding_min) / 60.0, 1) AS total_holding_hours,
            ROUND(AVG(CASE WHEN stage_batch_holding_min > {_thresh_val} THEN 100.0 ELSE 0.0 END), 1) AS pct_above_thresh
        FROM p6_filtered_df
        WHERE wk_id_clean IS NOT NULL AND final_cooling_mode IS NOT NULL
        GROUP BY wk_id_clean, final_cooling_mode, assigned_wk_busy
        ORDER BY total_holding_hours DESC
        """
    )


@app.cell(hide_code=True)
def p6_interactive_charts(
    mo,
    p6_cooling_filter,
    p6_filtered_df,
    p6_outlier_slider,
    p6_reactor_filter,
    pl,
    px,
):
    _order_stagger = ["<60m (Collision)", "60-120m (Tight)", "120-240m (Moderate)", ">240m (Well-Staggered)"]
    _pdf_s = (
        p6_filtered_df.select(["stage_batch_holding_min", "stagger_bucket", "final_cooling_mode", "reactor_no"])
        .filter(pl.col("stagger_bucket").is_in(_order_stagger))
        .to_pandas()
    )
    p6_stagger_fig = px.box(
        _pdf_s,
        x="stagger_bucket",
        y="stage_batch_holding_min",
        color="final_cooling_mode",
        category_orders={"stagger_bucket": _order_stagger},
        points="outliers",
        labels={
            "stagger_bucket": "Inter-Arrival Spacing Since Prior Reactor Ready-to-Push",
            "stage_batch_holding_min": "Batch Holding Time (min)",
            "final_cooling_mode": "Cooling Mode",
        },
        title=f"Holding Time by Reactor Finish Spacing (Filter: {p6_reactor_filter.value} / {p6_cooling_filter.value})",
    )
    p6_stagger_fig.add_hline(y=float(p6_outlier_slider.value), line_dash="dash", line_color="#C53030")
    p6_stagger_fig.update_layout(height=440)

    _cat_pdf = (
        p6_filtered_df.group_by("holding_comment_cat")
        .agg(
            (pl.col("stage_batch_holding_min").sum() / 60.0).alias("total_holding_hours"),
            pl.len().alias("n_batches"),
        )
        .sort("total_holding_hours", descending=False)
        .to_pandas()
    )
    p6_pareto_fig = px.bar(
        _cat_pdf,
        x="total_holding_hours",
        y="holding_comment_cat",
        orientation="h",
        text="n_batches",
        labels={
            "total_holding_hours": "Total Holding Hours Lost",
            "holding_comment_cat": "Categorized Delay Root Cause",
        },
        title="Holding Hours Lost by Root-Cause Category (Text = Batch Count)",
    )
    p6_pareto_fig.update_traces(texttemplate="%{text} batches", textposition="outside")
    p6_pareto_fig.update_layout(height=420)

    mo.vstack([mo.ui.plotly(p6_stagger_fig), mo.ui.plotly(p6_pareto_fig)])


if __name__ == "__main__":
    app.run()
