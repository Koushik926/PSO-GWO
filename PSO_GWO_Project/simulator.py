from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class Task:
    """Represents a cloud task (cloudlet)."""

    task_id: int
    task_length: int  # Million Instructions (MI)
    priority: int
    arrival_time: float


@dataclass
class VM:
    """Represents a virtual machine in the simulated cloud environment."""

    vm_id: int
    mips: float
    current_load: float = 0.0
    assigned_tasks: List[int] | None = None

    def __post_init__(self) -> None:
        if self.assigned_tasks is None:
            self.assigned_tasks = []


class CloudEnvironment:
    """
    Generates cloud tasks and virtual machines with reproducibility.

    Why cloud scheduling matters:
    - Cloud providers run thousands of tasks on shared VM resources.
    - A good scheduler improves response speed, cost-efficiency, and resource usage.
    - Optimization methods can significantly reduce congestion and makespan.
    """

    def __init__(
        self,
        num_vms: int,
        num_tasks: int,
        base_mips: int,
        seed: int = 42,
    ) -> None:
        self.num_vms = num_vms
        self.num_tasks = num_tasks
        self.base_mips = base_mips
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate_tasks(self) -> List[Task]:
        """Generate task set with task_length, priority, and arrival_time."""
        task_lengths = self.rng.integers(100, 1001, size=self.num_tasks)
        priorities = self.rng.integers(1, 11, size=self.num_tasks)
        arrival_times = np.round(self.rng.uniform(0, 50, size=self.num_tasks), 3)

        tasks = [
            Task(
                task_id=i,
                task_length=int(task_lengths[i]),
                priority=int(priorities[i]),
                arrival_time=float(arrival_times[i]),
            )
            for i in range(self.num_tasks)
        ]
        return tasks

    def generate_vms(self) -> List[VM]:
        """Generate VM pool with mild heterogeneity around base MIPS."""
        noise = self.rng.uniform(0.85, 1.15, size=self.num_vms)
        vm_mips = np.round(self.base_mips * noise, 2)
        vms = [
            VM(vm_id=i, mips=float(vm_mips[i]), current_load=0.0, assigned_tasks=[])
            for i in range(self.num_vms)
        ]
        return vms


def simulate_schedule(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    assignment: np.ndarray,
) -> Dict[str, np.ndarray | Dict[int, List[int]]]:
    """
    Simulate execution timeline for a task->VM assignment.

    The simulation uses arrival-time-aware scheduling on each VM:
    start_time = max(vm_available_time, task.arrival_time)
    finish_time = start_time + execution_time
    """
    num_vms = len(vms)
    num_tasks = len(tasks)

    if assignment.shape[0] != num_tasks:
        raise ValueError("Assignment length must match number of tasks.")

    assignment = np.clip(np.rint(assignment).astype(int), 0, num_vms - 1)

    vm_available = np.zeros(num_vms, dtype=float)
    vm_busy_times = np.zeros(num_vms, dtype=float)
    vm_task_map: Dict[int, List[int]] = {i: [] for i in range(num_vms)}

    start_times = np.zeros(num_tasks, dtype=float)
    finish_times = np.zeros(num_tasks, dtype=float)
    waiting_times = np.zeros(num_tasks, dtype=float)
    execution_times = np.zeros(num_tasks, dtype=float)

    arrival_order = np.argsort(np.array([t.arrival_time for t in tasks]))

    for task_idx in arrival_order:
        task = tasks[task_idx]
        vm_idx = int(assignment[task_idx])
        vm = vms[vm_idx]

        exec_time = task.task_length / vm.mips
        start_time = max(vm_available[vm_idx], task.arrival_time)
        finish_time = start_time + exec_time

        start_times[task_idx] = start_time
        finish_times[task_idx] = finish_time
        waiting_times[task_idx] = start_time - task.arrival_time
        execution_times[task_idx] = exec_time

        vm_available[vm_idx] = finish_time
        vm_busy_times[vm_idx] += exec_time
        vm_task_map[vm_idx].append(task_idx)

    vm_loads_mi = np.zeros(num_vms, dtype=float)
    for i in range(num_vms):
        vm_loads_mi[i] = sum(tasks[t_idx].task_length for t_idx in vm_task_map[i])

    return {
        "assignment": assignment,
        "start_times": start_times,
        "finish_times": finish_times,
        "waiting_times": waiting_times,
        "execution_times": execution_times,
        "vm_busy_times": vm_busy_times,
        "vm_loads_mi": vm_loads_mi,
        "vm_task_map": vm_task_map,
    }
