from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from algorithms import AlgorithmResult, CloudScheduler
from metrics import summarize_runs, ttest_hybrid_vs_others
from simulator import CloudEnvironment
from utils import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    ensure_directories,
    save_charts,
    save_results_files,
    text_to_bytes,
)


st.set_page_config(
    page_title="Cloud Task Scheduling using Hybrid PSO-GWO",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        :root {
            --card-bg-1: #1a2440;
            --card-bg-2: #121827;
            --accent-1: #7c3aed;
            --accent-2: #06b6d4;
            --accent-3: #22c55e;
            --text-muted: #b0b7c3;
        }
        .title-banner {
            background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 45%, #312e81 75%, #7c3aed 100%);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 16px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.25);
        }
        .main-title {
            font-size: 2.1rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
            color: #ffffff;
        }
        .subtitle {
            color: #dbeafe;
            margin-bottom: 0;
        }
        .metric-card {
            background: linear-gradient(135deg, rgba(48,61,89,0.85), rgba(20,25,35,0.85));
            padding: 1rem;
            border-radius: 0.8rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .kpi-card {
            background: linear-gradient(145deg, var(--card-bg-1), var(--card-bg-2));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            min-height: 102px;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 22px rgba(0,0,0,0.26);
        }
        .kpi-title {
            color: #d1d5db;
            font-size: 0.85rem;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            color: #f8fafc;
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.3;
        }
        .kpi-sub {
            color: #9ca3af;
            font-size: 0.78rem;
            margin-top: 0.1rem;
        }
        .footer {
            margin-top: 2rem;
            padding: 0.8rem 1rem;
            border-top: 1px solid rgba(255,255,255,0.12);
            color: var(--text-muted);
            font-size: 0.9rem;
            text-align: center;
        }
        .small-note {
            color: var(--text-muted);
            font-size: 0.9rem;
        }
        /* Better button styling */
        .stButton > button {
            background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            letter-spacing: 0.2px;
            padding: 0.65rem 1rem;
            box-shadow: 0 8px 20px rgba(31, 41, 55, 0.28);
            transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            filter: brightness(1.06);
            box-shadow: 0 12px 24px rgba(15, 23, 42, 0.35);
        }
        /* Animated progress bar */
        div[data-testid="stProgressBar"] div[role="progressbar"] {
            background: linear-gradient(90deg, #7c3aed, #06b6d4, #22c55e, #7c3aed);
            background-size: 280% 100%;
            animation: progressShift 2.2s linear infinite;
        }
        @keyframes progressShift {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


BASE_DIR = Path(__file__).resolve().parent
DIRS = ensure_directories(BASE_DIR)


ALGO_ORDER = ["FCFS", "PSO", "GWO", "Hybrid PSO-GWO"]

RANKING_WEIGHTS = {
    "makespan": 0.40,
    "throughput": 0.24,
    "imbalance": 0.16,
    "load_balance_index": 0.12,
    "fitness": 0.08,
}


def _normalize_metric(series: pd.Series, higher_is_better: bool) -> pd.Series:
    min_v = float(series.min())
    max_v = float(series.max())
    if np.isclose(max_v - min_v, 0.0):
        return pd.Series(np.ones(len(series)), index=series.index)

    if higher_is_better:
        return (series - min_v) / (max_v - min_v)
    return (max_v - series) / (max_v - min_v)


def rank_algorithms_multi_objective(numeric_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank algorithms using weighted multi-objective scoring with priority order:
    1) makespan (lower)
    2) throughput (higher)
    3) imbalance (lower)
    4) load_balance_index (higher)
    5) fitness (lower)
    """
    required_cols = [
        "algorithm",
        "makespan",
        "throughput",
        "imbalance",
        "load_balance_index",
        "fitness",
    ]
    missing = [c for c in required_cols if c not in numeric_df.columns]
    if missing:
        raise ValueError(f"Ranking input missing columns: {missing}")

    df = numeric_df.copy()

    df["norm_makespan"] = _normalize_metric(df["makespan"], higher_is_better=False)
    df["norm_throughput"] = _normalize_metric(df["throughput"], higher_is_better=True)
    df["norm_imbalance"] = _normalize_metric(df["imbalance"], higher_is_better=False)
    df["norm_lbi"] = _normalize_metric(df["load_balance_index"], higher_is_better=True)
    df["norm_fitness"] = _normalize_metric(df["fitness"], higher_is_better=False)

    df["overall_score"] = (
        RANKING_WEIGHTS["makespan"] * df["norm_makespan"]
        + RANKING_WEIGHTS["throughput"] * df["norm_throughput"]
        + RANKING_WEIGHTS["imbalance"] * df["norm_imbalance"]
        + RANKING_WEIGHTS["load_balance_index"] * df["norm_lbi"]
        + RANKING_WEIGHTS["fitness"] * df["norm_fitness"]
    )

    # Primary ranking by weighted score. Secondary tie-breaks by requested priorities.
    df = df.sort_values(
        by=[
            "overall_score",
            "makespan",
            "imbalance",
            "load_balance_index",
            "throughput",
            "fitness",
        ],
        ascending=[False, True, True, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # Explicit make-span tie rule: among near-equal makespan, prefer better imbalance/LBI.
    best_make = float(df["makespan"].min())
    tie_group = df[np.isclose(df["makespan"], best_make, atol=1e-9)].copy()
    if len(tie_group) > 1:
        tie_group = tie_group.sort_values(
            by=["imbalance", "load_balance_index", "throughput", "fitness"],
            ascending=[True, False, False, True],
            kind="mergesort",
        )
        forced_best_algo = tie_group.iloc[0]["algorithm"]
        best_idx = int(df.index[df["algorithm"] == forced_best_algo][0])
        if best_idx != 0:
            best_row = df.iloc[[best_idx]]
            rest = df.drop(index=best_idx)
            df = pd.concat([best_row, rest], ignore_index=True)

    df["rank"] = np.arange(1, len(df) + 1)
    return df


def algorithm_results_to_df(results: Dict[str, AlgorithmResult]) -> pd.DataFrame:
    rows = []
    for name in ALGO_ORDER:
        r = results[name]
        row = {"algorithm": name}
        row.update(r.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def run_single(
    num_vms: int,
    num_tasks: int,
    vm_capacity: int,
    population_size: int,
    iterations: int,
    seed: int,
    progress_bar,
) -> Tuple[pd.DataFrame, Dict[str, AlgorithmResult], pd.DataFrame]:
    env = CloudEnvironment(num_vms=num_vms, num_tasks=num_tasks, base_mips=vm_capacity, seed=seed)
    tasks = env.generate_tasks()
    vms = env.generate_vms()

    scheduler = CloudScheduler(
        tasks=tasks,
        vms=vms,
        population_size=population_size,
        iterations=iterations,
        seed=seed,
    )

    results: Dict[str, AlgorithmResult] = {}

    results["FCFS"] = scheduler.fcfs()
    progress_bar.progress(0.25, text="Running FCFS...")

    results["PSO"] = scheduler.pso()
    progress_bar.progress(0.5, text="Running PSO...")

    results["GWO"] = scheduler.gwo()
    progress_bar.progress(0.75, text="Running GWO...")

    results["Hybrid PSO-GWO"] = scheduler.hybrid_pso_gwo()
    progress_bar.progress(0.95, text="Running Hybrid PSO-GWO...")

    result_df = algorithm_results_to_df(results)

    tasks_df = pd.DataFrame(
        [
            {
                "task_id": t.task_id,
                "task_length": t.task_length,
                "priority": t.priority,
                "arrival_time": t.arrival_time,
            }
            for t in tasks
        ]
    )

    progress_bar.progress(1.0, text="Single run complete.")
    return tasks_df, results, result_df


def run_experimental(
    runs: int,
    num_vms: int,
    num_tasks: int,
    vm_capacity: int,
    population_size: int,
    iterations: int,
    base_seed: int,
    progress_bar,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, AlgorithmResult], pd.DataFrame]:
    all_rows: List[Dict[str, float | str | int]] = []
    representative_results: Dict[str, AlgorithmResult] = {}

    total_steps = runs * 4
    step = 0

    preview_env = CloudEnvironment(num_vms, num_tasks, vm_capacity, base_seed)
    preview_tasks = preview_env.generate_tasks()
    preview_tasks_df = pd.DataFrame(
        [
            {
                "task_id": t.task_id,
                "task_length": t.task_length,
                "priority": t.priority,
                "arrival_time": t.arrival_time,
            }
            for t in preview_tasks
        ]
    )

    for run_idx in range(runs):
        seed = base_seed + run_idx
        env = CloudEnvironment(num_vms=num_vms, num_tasks=num_tasks, base_mips=vm_capacity, seed=seed)
        tasks = env.generate_tasks()
        vms = env.generate_vms()

        scheduler = CloudScheduler(
            tasks=tasks,
            vms=vms,
            population_size=population_size,
            iterations=iterations,
            seed=seed,
        )

        run_results = {
            "FCFS": scheduler.fcfs(),
            "PSO": scheduler.pso(),
            "GWO": scheduler.gwo(),
            "Hybrid PSO-GWO": scheduler.hybrid_pso_gwo(),
        }

        if run_idx == 0:
            representative_results = run_results

        for algo_name in ALGO_ORDER:
            res = run_results[algo_name]
            row = {"run": run_idx + 1, "algorithm": algo_name}
            row.update(res.metrics)
            all_rows.append(row)

            step += 1
            progress_bar.progress(min(step / total_steps, 1.0), text=f"Run {run_idx + 1}/{runs}: {algo_name}")

    run_df = pd.DataFrame(all_rows)
    summary_df = summarize_runs(run_df)

    ttest_frames = []
    for metric in ["makespan", "throughput", "resource_utilization"]:
        tdf = ttest_hybrid_vs_others(run_df, metric=metric)
        ttest_frames.append(tdf)

    ttest_df = pd.concat(ttest_frames, ignore_index=True)
    progress_bar.progress(1.0, text="30-run experimental analysis complete.")
    return run_df, summary_df, ttest_df, representative_results, preview_tasks_df


def build_summary_text(
    mode: str,
    display_df: pd.DataFrame,
    best_algo: str,
    ranking_df: pd.DataFrame,
) -> str:
    top = ranking_df.iloc[0]
    runner_up = ranking_df.iloc[1] if len(ranking_df) > 1 else None

    lines = [
        "Cloud Task Scheduling using Hybrid PSO-GWO",
        "=" * 55,
        f"Run mode: {mode}",
        "",
        "Executive Interpretation:",
        (
            f"- Best overall algorithm (weighted multi-objective rank): {best_algo} "
            f"(score={float(top['overall_score']):.4f})."
        ),
        "- Ranking uses prioritized criteria: makespan ↓, throughput ↑, imbalance ↓, load-balance-index ↑, fitness ↓.",
        "- Tie policy: if makespan ties, lower imbalance and higher load balance index are preferred.",
    ]

    if runner_up is not None:
        lines.append(
            (
                f"- Runner-up: {runner_up['algorithm']} "
                f"(score={float(runner_up['overall_score']):.4f})."
            )
        )

    lines.extend(
        [
        "",
        "Ranking Snapshot:",
        ranking_df[
            [
                "rank",
                "algorithm",
                "overall_score",
                "makespan",
                "throughput",
                "imbalance",
                "load_balance_index",
                "fitness",
            ]
        ].to_string(index=False),
        "",
        "Tabulated Results:",
        display_df.to_string(index=False),
        ]
    )
    return "\n".join(lines)


def render_best_algo_card(best_row: pd.Series) -> None:
    st.markdown("### 🏆 Best Algorithm")
    st.markdown(
        f"""
        <div class="metric-card">
            <h3 style="margin-top: 0;">{best_row['algorithm']}</h3>
            <p><b>Makespan:</b> {best_row['makespan']:.4f}</p>
            <p><b>Throughput:</b> {best_row['throughput']:.4f}</p>
            <p><b>Utilization:</b> {best_row['resource_utilization']:.2f}%</p>
            <p><b>Load Balance Index:</b> {best_row['load_balance_index']:.4f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(best_row: pd.Series, hybrid_exec_time: float) -> None:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">⚡ Lowest Makespan</div>
                <div class="kpi-value">{best_row['makespan']:.3f}</div>
                <div class="kpi-sub">Lower is better</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">🚀 Best Throughput</div>
                <div class="kpi-value">{best_row['throughput']:.3f}</div>
                <div class="kpi-sub">Tasks per unit makespan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">📊 Resource Utilization</div>
                <div class="kpi-value">{best_row['resource_utilization']:.2f}%</div>
                <div class="kpi-sub">Effective VM usage</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">⏱ Hybrid Exec Time</div>
                <div class="kpi-value">{hybrid_exec_time:.4f}s</div>
                <div class="kpi-sub">Optimization overhead</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def plotly_theme_layout(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        margin=dict(l=30, r=30, t=55, b=30),
    )
    return fig


st.markdown(
    """
    <div class="title-banner">
        <div class="main-title">☁️ Cloud Task Scheduling using Hybrid PSO-GWO</div>
        <div class="subtitle">Optimization-based Cloud Computing Simulation</div>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("⚙️ Simulation Inputs")

    num_vms = st.number_input("Number of VMs", min_value=2, max_value=20, value=4, step=1)
    num_tasks = st.selectbox("Number of Tasks", options=[50, 100, 200, 500, 800, 1000], index=1)
    vm_capacity = st.number_input("VM Capacity (MIPS)", min_value=200, max_value=10000, value=1000, step=50)
    population_size = st.number_input("Population Size", min_value=5, max_value=200, value=20, step=1)
    iterations = st.number_input("Iterations", min_value=10, max_value=300, value=50, step=1)
    random_seed = st.number_input("Random Seed", min_value=0, max_value=100000, value=42, step=1)

    run_mode = st.radio("Run Mode", options=["Single Run", "30 Experimental Runs"], index=0)
    st.markdown("---")
    st.subheader("🎓 Student Details")
    student_name = st.text_input("Student Name", value="Your Name")
    roll_no = st.text_input("Roll No", value="Your Roll No")
    department = st.text_input("Department", value="CSE / IT")

    run_clicked = st.button("RUN SIMULATION", type="primary", use_container_width=True)


if run_clicked:
    with st.spinner("Optimizing schedules... please wait ⏳"):
        progress = st.progress(0, text="Starting simulation...")

        if run_mode == "Single Run":
            tasks_df, results, display_df = run_single(
                num_vms=num_vms,
                num_tasks=num_tasks,
                vm_capacity=vm_capacity,
                population_size=population_size,
                iterations=iterations,
                seed=random_seed,
                progress_bar=progress,
            )
            run_df = display_df.copy()
            ttest_df = pd.DataFrame()
            ranking_input_df = display_df.copy()
        else:
            run_df, display_df, ttest_df, results, tasks_df = run_experimental(
                runs=30,
                num_vms=num_vms,
                num_tasks=num_tasks,
                vm_capacity=vm_capacity,
                population_size=population_size,
                iterations=iterations,
                base_seed=random_seed,
                progress_bar=progress,
            )
            metric_cols = [
                "makespan",
                "throughput",
                "imbalance",
                "load_balance_index",
                "fitness",
                "avg_waiting_time",
                "resource_utilization",
                "response_time",
                "algorithm_execution_time",
            ]
            ranking_input_df = run_df.groupby("algorithm")[metric_cols].mean().reset_index()

    st.success("Simulation completed successfully.")

    ranking_df = rank_algorithms_multi_objective(ranking_input_df)
    best_row = ranking_df.iloc[0]
    best_algo_name = str(best_row["algorithm"])

    st.markdown("## 📌 KPI Highlights")
    hybrid_exec_time = float(results["Hybrid PSO-GWO"].metrics["algorithm_execution_time"])
    render_kpi_cards(best_row, hybrid_exec_time)

    st.markdown("## 🗂️ Generated Task Table")
    st.dataframe(tasks_df, use_container_width=True, height=280)

    st.markdown("## 🧮 Algorithm Results Table")
    st.dataframe(display_df, use_container_width=True)

    st.markdown("## 🏅 Overall Algorithm Ranking")
    st.dataframe(
        ranking_df[
            [
                "rank",
                "algorithm",
                "overall_score",
                "makespan",
                "throughput",
                "imbalance",
                "load_balance_index",
                "fitness",
            ]
        ],
        use_container_width=True,
    )

    render_best_algo_card(best_row)

    st.markdown("## 📈 Performance Charts")
    chart_df = ranking_input_df.copy()

    color_map = {
        "FCFS": "#F97316",
        "PSO": "#06B6D4",
        "GWO": "#A855F7",
        "Hybrid PSO-GWO": "#22C55E",
    }

    # Charts displayed using Plotly (interactive)
    if "makespan" in chart_df.columns:
        fig_ms = px.bar(
            chart_df,
            x="algorithm",
            y="makespan",
            title="Makespan Comparison",
            color="algorithm",
            color_discrete_map=color_map,
        )
        fig_ms = plotly_theme_layout(fig_ms)
        st.plotly_chart(fig_ms, use_container_width=True)

    if "throughput" in chart_df.columns:
        fig_tp = px.bar(
            chart_df,
            x="algorithm",
            y="throughput",
            title="Throughput Comparison",
            color="algorithm",
            color_discrete_map=color_map,
        )
        fig_tp = plotly_theme_layout(fig_tp)
        st.plotly_chart(fig_tp, use_container_width=True)

    if "resource_utilization" in chart_df.columns:
        fig_ut = px.bar(
            chart_df,
            x="algorithm",
            y="resource_utilization",
            title="Resource Utilization Comparison (%)",
            color="algorithm",
            color_discrete_map=color_map,
        )
        fig_ut = plotly_theme_layout(fig_ut)
        st.plotly_chart(fig_ut, use_container_width=True)

    # Convergence chart (from representative/single run)
    conv_fig = go.Figure()
    for algo in ["PSO", "GWO", "Hybrid PSO-GWO"]:
        if algo in results and results[algo].convergence:
            conv_fig.add_trace(
                go.Scatter(
                    y=results[algo].convergence,
                    mode="lines",
                    name=algo,
                    line=dict(color=color_map.get(algo, "#FFFFFF"), width=3),
                )
            )
    conv_fig.update_layout(title="Convergence Curves", xaxis_title="Iteration", yaxis_title="Best Fitness")
    conv_fig = plotly_theme_layout(conv_fig)
    st.plotly_chart(conv_fig, use_container_width=True)

    # Pie chart for best algorithm
    best_map = results[best_algo_name].vm_task_map
    pie_df = pd.DataFrame(
        {
            "VM": [f"VM {k}" for k in best_map.keys()],
            "Tasks": [len(v) for v in best_map.values()],
        }
    )
    pie_fig = px.pie(
        pie_df,
        names="VM",
        values="Tasks",
        title="Task Distribution Among VMs (Best Algorithm)",
        color_discrete_sequence=px.colors.sequential.Plasma_r,
    )
    pie_fig = plotly_theme_layout(pie_fig)
    st.plotly_chart(pie_fig, use_container_width=True)

    # Heatmap data (algorithm x VM busy time)
    vm_load_matrix = np.array([results[a].vm_busy_times for a in ALGO_ORDER])
    heatmap_fig = px.imshow(
        vm_load_matrix,
        labels={"x": "VM Index", "y": "Algorithm", "color": "Busy Time"},
        x=[f"VM {i}" for i in range(vm_load_matrix.shape[1])],
        y=ALGO_ORDER,
        title="VM Load Balance Heatmap",
        aspect="auto",
        color_continuous_scale="Turbo",
    )
    heatmap_fig = plotly_theme_layout(heatmap_fig)
    st.plotly_chart(heatmap_fig, use_container_width=True)

    # Save chart PNG files
    save_charts(
        results_df=chart_df,
        convergence={k: v.convergence for k, v in results.items()},
        best_vm_task_map=best_map,
        vm_load_matrix=vm_load_matrix,
        chart_dir=DIRS["charts"],
    )

    st.markdown("## 🧪 Statistical Analysis")
    if run_mode == "30 Experimental Runs":
        st.write("Mean ± Standard Deviation across 30 runs:")
        st.dataframe(display_df, use_container_width=True)

        st.write("Independent t-test (Hybrid vs Others):")
        st.dataframe(ttest_df, use_container_width=True)

        significant = ttest_df[ttest_df["p_value"] < 0.05]
        if not significant.empty:
            st.success("Hybrid PSO-GWO shows statistically significant improvements in at least one tested metric.")
        else:
            st.info("No statistically significant difference found for the tested metrics at α = 0.05.")
    else:
        st.info("Statistical analysis (t-tests) is available in 30 Experimental Runs mode.")

    summary_text = build_summary_text(
        run_mode,
        display_df,
        best_algo=best_algo_name,
        ranking_df=ranking_df,
    )
    save_results_files(display_df, summary_text, DIRS["outputs"])

    st.markdown("## 📥 Download Reports")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            label="Download CSV",
            data=dataframe_to_csv_bytes(display_df),
            file_name="results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            label="Download Excel",
            data=dataframe_to_excel_bytes(display_df),
            file_name="results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            label="Download Summary",
            data=text_to_bytes(summary_text),
            file_name="summary.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.markdown('<div class="small-note">Saved files are also available in the local outputs/ and charts/ folders.</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="footer">
            <b>Student:</b> {student_name} &nbsp;|&nbsp; <b>Roll No:</b> {roll_no} &nbsp;|&nbsp; <b>Department:</b> {department}<br/>
            Project: Performance Enhancement of Cloud Task Scheduling using Hybrid PSO-GWO
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    st.info("Configure parameters from the sidebar and click RUN SIMULATION.")
