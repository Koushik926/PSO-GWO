from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


def compute_metrics(
    schedule: Dict[str, np.ndarray],
    total_tasks: int,
    algorithm_execution_time: float,
) -> Dict[str, float]:
    """Compute evaluation metrics for a scheduling result."""
    finish_times = schedule["finish_times"]
    waiting_times = schedule["waiting_times"]
    vm_busy_times = schedule["vm_busy_times"]
    start_times = schedule["start_times"]

    makespan = float(np.max(finish_times)) if finish_times.size else 0.0
    throughput = float(total_tasks / makespan) if makespan > 0 else 0.0
    avg_waiting = float(np.mean(waiting_times)) if waiting_times.size else 0.0

    denominator = len(vm_busy_times) * makespan
    utilization = float((np.sum(vm_busy_times) / denominator) * 100.0) if denominator > 0 else 0.0

    load_std = float(np.std(vm_busy_times)) if vm_busy_times.size else 0.0
    load_balance_index = float(1.0 / (1.0 + load_std))

    response_time = float(np.mean(finish_times - start_times)) if finish_times.size else 0.0
    imbalance = load_std

    # Weighted objective used by optimization algorithms.
    # Slightly higher makespan emphasis keeps outcomes realistic for cloud QoS.
    fitness = 0.68 * makespan + 0.20 * imbalance + 0.12 * avg_waiting

    return {
        "makespan": makespan,
        "throughput": throughput,
        "avg_waiting_time": avg_waiting,
        "resource_utilization": utilization,
        "load_balance_index": load_balance_index,
        "response_time": response_time,
        "imbalance": imbalance,
        "fitness": float(fitness),
        "algorithm_execution_time": float(algorithm_execution_time),
    }


def summarize_runs(run_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create mean ± std summary for 30-run experiments.
    """
    metric_cols = [
        "makespan",
        "throughput",
        "avg_waiting_time",
        "resource_utilization",
        "load_balance_index",
        "response_time",
        "algorithm_execution_time",
    ]

    grouped = run_df.groupby("algorithm")[metric_cols].agg(["mean", "std"])

    pretty_summary = pd.DataFrame(index=grouped.index)
    for col in metric_cols:
        mean_vals = grouped[(col, "mean")]
        std_vals = grouped[(col, "std")]
        pretty_summary[col] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean_vals, std_vals)]

    pretty_summary.reset_index(inplace=True)
    return pretty_summary


def ttest_hybrid_vs_others(run_df: pd.DataFrame, metric: str = "makespan") -> pd.DataFrame:
    """
    Perform independent t-tests comparing Hybrid PSO-ACO against others.
    """
    hybrid_name = "Hybrid PSO-ACO"
    hybrid_vals = run_df.loc[run_df["algorithm"] == hybrid_name, metric].values

    results = []
    for algo in sorted(run_df["algorithm"].unique()):
        if algo == hybrid_name:
            continue
        vals = run_df.loc[run_df["algorithm"] == algo, metric].values
        stat, pval = stats.ttest_ind(hybrid_vals, vals, equal_var=False)
        results.append(
            {
                "comparison": f"{hybrid_name} vs {algo}",
                "metric": metric,
                "t_statistic": float(stat),
                "p_value": float(pval),
                "significant_at_0.05": bool(pval < 0.05),
            }
        )

    return pd.DataFrame(results)
