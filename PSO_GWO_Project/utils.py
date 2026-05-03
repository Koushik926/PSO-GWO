from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def ensure_directories(base_dir: Path) -> Dict[str, Path]:
    outputs_dir = base_dir / "outputs"
    charts_dir = base_dir / "charts"
    assets_dir = base_dir / "assets"

    outputs_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    return {"outputs": outputs_dir, "charts": charts_dir, "assets": assets_dir}


def save_results_files(results_df: pd.DataFrame, summary_text: str, outputs_dir: Path) -> Dict[str, Path]:
    csv_path = outputs_dir / "results.csv"
    xlsx_path = outputs_dir / "results.xlsx"
    summary_path = outputs_dir / "summary.txt"

    results_df.to_csv(csv_path, index=False)
    results_df.to_excel(xlsx_path, index=False, engine="openpyxl")
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "csv": csv_path,
        "xlsx": xlsx_path,
        "summary": summary_path,
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
    buffer.seek(0)
    return buffer.read()


def text_to_bytes(text: str) -> bytes:
    return text.encode("utf-8")


def save_charts(
    results_df: pd.DataFrame,
    convergence: Dict[str, List[float]],
    best_vm_task_map: Dict[int, List[int]],
    vm_load_matrix: np.ndarray,
    chart_dir: Path,
) -> Dict[str, Path]:
    sns.set_theme(style="darkgrid")
    chart_paths: Dict[str, Path] = {}

    # 1) Makespan comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=results_df, x="algorithm", y="makespan", palette="Blues_d", ax=ax)
    ax.set_title("Makespan Comparison")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Makespan")
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = chart_dir / "makespan_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["makespan"] = path

    # 2) Throughput comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=results_df, x="algorithm", y="throughput", palette="Greens_d", ax=ax)
    ax.set_title("Throughput Comparison")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Throughput")
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = chart_dir / "throughput_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["throughput"] = path

    # 3) Utilization comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=results_df, x="algorithm", y="resource_utilization", palette="Purples_d", ax=ax)
    ax.set_title("Resource Utilization Comparison (%)")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Utilization (%)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = chart_dir / "utilization_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["utilization"] = path

    # 4) Convergence curve
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in ["PSO", "GWO", "Hybrid PSO-GWO"]:
        if name in convergence and len(convergence[name]) > 0:
            ax.plot(convergence[name], label=name, linewidth=2)
    ax.set_title("Convergence Curves")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness")
    ax.legend()
    plt.tight_layout()
    path = chart_dir / "convergence_curve.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["convergence"] = path

    # 5) Pie chart for best algorithm task distribution among VMs
    vm_ids = sorted(best_vm_task_map.keys())
    task_counts = [len(best_vm_task_map[vm]) for vm in vm_ids]
    fig, ax = plt.subplots(figsize=(7, 7))
    labels = [f"VM {vm}" for vm in vm_ids]
    ax.pie(task_counts, labels=labels, autopct="%1.1f%%", startangle=140)
    ax.set_title("Task Distribution Among VMs (Best Algorithm)")
    plt.tight_layout()
    path = chart_dir / "task_distribution_pie.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["pie"] = path

    # 6) Heatmap: VM load balance across algorithms
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(vm_load_matrix, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax)
    ax.set_title("VM Load Balance Heatmap (Busy Time)")
    ax.set_xlabel("VM Index")
    ax.set_ylabel("Algorithm")
    plt.tight_layout()
    path = chart_dir / "vm_load_heatmap.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths["heatmap"] = path

    return chart_paths
