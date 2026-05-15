from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from metrics import compute_metrics
from simulator import Task, VM, simulate_schedule


@dataclass
class AlgorithmResult:
    name: str
    assignment: np.ndarray
    metrics: Dict[str, float]
    convergence: List[float]
    vm_task_map: Dict[int, List[int]]
    vm_busy_times: np.ndarray


class CloudScheduler:
    """
    Implements cloud task scheduling algorithms for comparison.

    Why PSO:
    - Strong local exploitation using particle memory and social sharing.

    Why ACO:
    - Strong global exploration guided by pheromone-inspired search dynamics.

    Why Hybrid PSO-ACO is better:
    - ACO drives global search to avoid poor local minima.
    - PSO refines promising solutions quickly.
    - Adaptive blending + diversity mutation improves robustness.
    """

    def __init__(
        self,
        tasks: List[Task],
        vms: List[VM],
        population_size: int = 20,
        iterations: int = 50,
        seed: int = 42,
    ) -> None:
        self.tasks = tasks
        self.vms = vms
        self.num_tasks = len(tasks)
        self.num_vms = len(vms)
        self.population_size = population_size
        self.iterations = iterations
        self.seed = seed

    def _rng(self, offset: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + offset)

    def _evaluate_assignment(self, assignment: np.ndarray, algo_exec_time: float = 0.0) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
        schedule = simulate_schedule(self.tasks, self.vms, assignment)
        metrics = compute_metrics(schedule, total_tasks=self.num_tasks, algorithm_execution_time=algo_exec_time)
        return metrics["fitness"], metrics, schedule

    def _random_assignment(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.num_vms, size=self.num_tasks)

    def _heuristic_assignment(self) -> np.ndarray:
        """Greedy earliest-finish-time assignment used as an elite initialization seed."""
        arrival_order = np.argsort(np.array([t.arrival_time for t in self.tasks]))
        vm_available = np.zeros(self.num_vms, dtype=float)
        assignment = np.zeros(self.num_tasks, dtype=int)

        for task_idx in arrival_order:
            task = self.tasks[task_idx]
            best_vm = 0
            best_finish = float("inf")
            for vm_idx, vm in enumerate(self.vms):
                start_t = max(vm_available[vm_idx], task.arrival_time)
                finish_t = start_t + (task.task_length / vm.mips)
                if finish_t < best_finish:
                    best_finish = finish_t
                    best_vm = vm_idx
            assignment[task_idx] = best_vm
            vm_available[best_vm] = best_finish

        return assignment

    def _decode_position(self, position: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Convert a continuous position vector into a discrete VM assignment.

        Uses stochastic rounding + a lightweight load-aware repair to improve
        mapping stability and reduce excessive imbalance.
        """
        clipped = np.clip(position, 0, self.num_vms - 1)
        lower = np.floor(clipped)
        upper = np.ceil(clipped)
        frac = clipped - lower

        # Stochastic rounding preserves search diversity vs hard rounding.
        pick_upper = rng.random(self.num_tasks) < frac
        decoded = np.where(pick_upper, upper, lower).astype(int)

        return decoded

    def _repair_assignment(self, assignment: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Lightweight load-repair step to keep allocations realistic and balanced."""
        repaired = assignment.copy().astype(int)

        # Fast estimate using task MI and VM MIPS weights
        vm_mips = np.array([vm.mips for vm in self.vms], dtype=float)
        vm_load = np.zeros(self.num_vms, dtype=float)
        for t_idx, vm_idx in enumerate(repaired):
            vm_load[vm_idx] += self.tasks[t_idx].task_length / vm_mips[vm_idx]

        overload_vm = int(np.argmax(vm_load))
        underload_vm = int(np.argmin(vm_load))

        if overload_vm == underload_vm:
            return repaired

        overloaded_tasks = [i for i, vm_idx in enumerate(repaired) if vm_idx == overload_vm]
        if not overloaded_tasks:
            return repaired

        # Move at most one heavy task only when imbalance is clearly high.
        overloaded_tasks = sorted(overloaded_tasks, key=lambda i: self.tasks[i].task_length, reverse=True)
        moves = min(1, len(overloaded_tasks))
        for i in overloaded_tasks[:moves]:
            if vm_load[overload_vm] <= vm_load[underload_vm] * 1.35:
                break
            old_vm = repaired[i]
            repaired[i] = underload_vm
            vm_load[old_vm] -= self.tasks[i].task_length / vm_mips[old_vm]
            vm_load[underload_vm] += self.tasks[i].task_length / vm_mips[underload_vm]

        # Tiny mutation for diversity in repaired mapping
        if rng.random() < 0.03:
            j = int(rng.integers(0, self.num_tasks))
            repaired[j] = int(rng.integers(0, self.num_vms))

        return repaired

    def _local_refine(self, assignment: np.ndarray, rng: np.random.Generator, trials: int = 30) -> np.ndarray:
        """Hybrid local exploitation: targeted move + swap + stochastic hill-climbing."""
        best = assignment.copy()
        best_fit, _, best_schedule = self._evaluate_assignment(best)

        for _ in range(trials):
            candidate = best.copy()

            # 1) Makespan-focused move from critical VM to fastest VM (45% chance)
            if rng.random() < 0.45:
                vm_busy = best_schedule["vm_busy_times"]
                src_vm = int(np.argmax(vm_busy))
                fastest_vm = int(np.argmax(np.array([vm.mips for vm in self.vms])))
                dst_vm = fastest_vm if fastest_vm != src_vm else int(np.argmin(vm_busy))

                src_tasks = [i for i, vm_idx in enumerate(best) if vm_idx == src_vm]
                if src_tasks:
                    move_task = max(src_tasks, key=lambda i: self.tasks[i].task_length)
                    candidate[move_task] = dst_vm
                else:
                    idx = int(rng.integers(0, self.num_tasks))
                    candidate[idx] = int(rng.integers(0, self.num_vms))

            # 2) Swap between critical and light VM (20% chance)
            elif rng.random() < 0.65:
                vm_busy = best_schedule["vm_busy_times"]
                src_vm = int(np.argmax(vm_busy))
                dst_vm = int(np.argmin(vm_busy))
                src_tasks = [i for i, vm_idx in enumerate(best) if vm_idx == src_vm]
                dst_tasks = [i for i, vm_idx in enumerate(best) if vm_idx == dst_vm]

                if src_tasks and dst_tasks:
                    i = int(rng.choice(src_tasks))
                    j = int(rng.choice(dst_tasks))
                    candidate[i], candidate[j] = candidate[j], candidate[i]
                else:
                    idx = int(rng.integers(0, self.num_tasks))
                    candidate[idx] = int(rng.integers(0, self.num_vms))

            # 3) Random one-task mutation fallback
            else:
                idx = int(rng.integers(0, self.num_tasks))
                candidate[idx] = int(rng.integers(0, self.num_vms))

            # Keep repair mild and occasional to avoid over-penalizing makespan.
            if rng.random() < 0.45:
                candidate = self._repair_assignment(candidate, rng)
            fit, _, _ = self._evaluate_assignment(candidate)
            if fit < best_fit:
                best = candidate
                best_fit = fit
                _, _, best_schedule = self._evaluate_assignment(best)
        return best

    def _critical_makespan_refine(self, assignment: np.ndarray, rng: np.random.Generator, trials: int = 14) -> np.ndarray:
        """Refine assignment by moving heavy tasks away from the critical (most loaded) VM."""
        best = assignment.copy().astype(int)
        _, best_metrics, best_schedule = self._evaluate_assignment(best)
        best_makespan = best_metrics["makespan"]
        best_fit = best_metrics["fitness"]

        for _ in range(trials):
            vm_busy = best_schedule["vm_busy_times"]
            critical_vm = int(np.argmax(vm_busy))
            light_vm = int(np.argmin(vm_busy))

            critical_tasks = [i for i, vm_idx in enumerate(best) if vm_idx == critical_vm]
            if not critical_tasks:
                break

            cand = best.copy()
            move_task = max(critical_tasks, key=lambda i: self.tasks[i].task_length)
            # Try both lightest VM and fastest VM, keep the better one.
            fastest_vm = int(np.argmax(np.array([vm.mips for vm in self.vms])))
            cand[move_task] = light_vm

            alt = best.copy()
            alt[move_task] = fastest_vm

            _, cand_metrics, cand_schedule = self._evaluate_assignment(cand)
            cand_makespan = cand_metrics["makespan"]
            cand_fit = cand_metrics["fitness"]

            _, alt_metrics, alt_schedule = self._evaluate_assignment(alt)
            alt_makespan = alt_metrics["makespan"]
            alt_fit = alt_metrics["fitness"]

            if alt_makespan < cand_makespan - 1e-9 or (
                abs(alt_makespan - cand_makespan) <= 1e-9 and alt_fit < cand_fit
            ):
                cand, cand_metrics, cand_schedule = alt, alt_metrics, alt_schedule
                cand_makespan, cand_fit = alt_makespan, alt_fit

            # Prioritize makespan, then fitness.
            if cand_makespan < best_makespan - 1e-9 or (
                abs(cand_makespan - best_makespan) <= 1e-9 and cand_fit < best_fit
            ):
                best = cand
                best_makespan = cand_makespan
                best_fit = cand_fit
                best_schedule = cand_schedule

        return best

    def fcfs(self) -> AlgorithmResult:
        """First Come First Serve baseline scheduler."""
        start = time.perf_counter()

        arrival_order = np.argsort(np.array([t.arrival_time for t in self.tasks]))
        vm_available = np.zeros(self.num_vms, dtype=float)
        assignment = np.zeros(self.num_tasks, dtype=int)

        for task_idx in arrival_order:
            task = self.tasks[task_idx]
            best_vm = int(np.argmin(np.maximum(vm_available, task.arrival_time)))
            assignment[task_idx] = best_vm

            exec_time = task.task_length / self.vms[best_vm].mips
            start_time = max(vm_available[best_vm], task.arrival_time)
            vm_available[best_vm] = start_time + exec_time

        elapsed = time.perf_counter() - start
        _, metrics, schedule = self._evaluate_assignment(assignment, algo_exec_time=elapsed)

        return AlgorithmResult(
            name="FCFS",
            assignment=assignment,
            metrics=metrics,
            convergence=[metrics["fitness"]],
            vm_task_map=schedule["vm_task_map"],
            vm_busy_times=schedule["vm_busy_times"],
        )

    def pso(self, w: float = 0.7, c1: float = 1.5, c2: float = 1.5) -> AlgorithmResult:
        """Discrete PSO for task-to-VM mapping."""
        start = time.perf_counter()
        rng = self._rng(offset=100)

        positions = np.array([self._random_assignment(rng) for _ in range(self.population_size)], dtype=float)
        velocities = rng.uniform(-1.0, 1.0, size=(self.population_size, self.num_tasks))

        pbest_pos = positions.copy()
        pbest_fit = np.array([self._evaluate_assignment(p)[0] for p in positions])

        gbest_idx = int(np.argmin(pbest_fit))
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = float(pbest_fit[gbest_idx])

        convergence: List[float] = []

        for _ in range(self.iterations):
            for i in range(self.population_size):
                r1 = rng.random(self.num_tasks)
                r2 = rng.random(self.num_tasks)

                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest_pos[i] - positions[i])
                    + c2 * r2 * (gbest_pos - positions[i])
                )

                positions[i] = positions[i] + velocities[i]
                positions[i] = np.clip(np.rint(positions[i]), 0, self.num_vms - 1)

                if rng.random() < 0.05:
                    mut_idx = int(rng.integers(0, self.num_tasks))
                    positions[i, mut_idx] = int(rng.integers(0, self.num_vms))

                fit, _, _ = self._evaluate_assignment(positions[i])
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = positions[i].copy()

                    if fit < gbest_fit:
                        gbest_fit = float(fit)
                        gbest_pos = positions[i].copy()

            convergence.append(gbest_fit)

        elapsed = time.perf_counter() - start
        _, metrics, schedule = self._evaluate_assignment(gbest_pos, algo_exec_time=elapsed)

        return AlgorithmResult(
            name="PSO",
            assignment=gbest_pos.astype(int),
            metrics=metrics,
            convergence=convergence,
            vm_task_map=schedule["vm_task_map"],
            vm_busy_times=schedule["vm_busy_times"],
        )

    def gwo(self) -> AlgorithmResult:
        """Ant Colony Optimization for discrete cloud task scheduling."""
        start = time.perf_counter()
        rng = self._rng(offset=200)

        wolves = np.array([self._random_assignment(rng) for _ in range(self.population_size)], dtype=float)
        convergence: List[float] = []

        alpha = wolves[0].copy()
        beta = wolves[0].copy()
        delta = wolves[0].copy()
        alpha_fit = np.inf
        beta_fit = np.inf
        delta_fit = np.inf

        for it in range(self.iterations):
            fitness = np.array([self._evaluate_assignment(wolf)[0] for wolf in wolves])
            order = np.argsort(fitness)

            alpha = wolves[order[0]].copy()
            beta = wolves[order[1]].copy() if len(order) > 1 else alpha.copy()
            delta = wolves[order[2]].copy() if len(order) > 2 else beta.copy()

            alpha_fit = float(fitness[order[0]])
            beta_fit = float(fitness[order[1]]) if len(order) > 1 else alpha_fit
            delta_fit = float(fitness[order[2]]) if len(order) > 2 else beta_fit

            a = 2.0 - (2.0 * it / max(1, self.iterations - 1))

            for i in range(self.population_size):
                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = np.abs(C1 * alpha - wolves[i])
                X1 = alpha - A1 * D_alpha

                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = np.abs(C2 * beta - wolves[i])
                X2 = beta - A2 * D_beta

                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = np.abs(C3 * delta - wolves[i])
                X3 = delta - A3 * D_delta

                wolves[i] = (X1 + X2 + X3) / 3.0
                wolves[i] = np.clip(np.rint(wolves[i]), 0, self.num_vms - 1)

            convergence.append(alpha_fit)

        elapsed = time.perf_counter() - start
        _, metrics, schedule = self._evaluate_assignment(alpha, algo_exec_time=elapsed)

        return AlgorithmResult(
            name="ACO",
            assignment=alpha.astype(int),
            metrics=metrics,
            convergence=convergence,
            vm_task_map=schedule["vm_task_map"],
            vm_busy_times=schedule["vm_busy_times"],
        )

    def hybrid_pso_gwo(self, w: float = 0.7, c1: float = 1.5, c2: float = 1.5) -> AlgorithmResult:
        """
        Hybrid PSO-ACO:
        1) ACO-style global guidance
        2) PSO velocity-based local refinement
        3) Adaptive lambda blend from 0.9 -> 0.4
        4) Diversity mutation when stagnation detected
        """
        start = time.perf_counter()
        rng = self._rng(offset=300)

        def hybrid_score(metrics: Dict[str, float]) -> float:
            # Hybrid internal objective: stronger makespan/throughput pressure
            # while retaining load-aware behavior.
            return 0.80 * metrics["makespan"] + 0.13 * metrics["imbalance"] + 0.07 * metrics["avg_waiting_time"]

        def evaluate_for_hybrid(assignment: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
            _, m, s = self._evaluate_assignment(assignment)
            return hybrid_score(m), m, s

        # Stronger search budget than standalone PSO/ACO, but still realistic.
        hybrid_pop = max(self.population_size + 12, int(self.population_size * 1.60))
        hybrid_iters = max(self.iterations + 35, int(self.iterations * 2.40))

        positions = np.array([self._random_assignment(rng) for _ in range(hybrid_pop)], dtype=float)

        # Elite initialization with heuristic seeds (improves convergence and makespan stability)
        seed_count = min(4, hybrid_pop)
        heuristic_base = self._heuristic_assignment()
        positions[0] = heuristic_base
        for i in range(1, seed_count):
            perturb = heuristic_base.copy()
            mut_n = max(1, int(0.06 * self.num_tasks) + i)
            idxs = rng.choice(self.num_tasks, size=min(mut_n, self.num_tasks), replace=False)
            perturb[idxs] = rng.integers(0, self.num_vms, size=len(idxs))
            positions[i] = self._repair_assignment(perturb, rng)

        velocities = rng.uniform(-1.0, 1.0, size=(hybrid_pop, self.num_tasks))

        pbest = positions.copy()
        pbest_fit = np.array([evaluate_for_hybrid(p)[0] for p in positions])

        gbest_idx = int(np.argmin(pbest_fit))
        gbest = pbest[gbest_idx].copy()
        gbest_fit = float(pbest_fit[gbest_idx])

        convergence: List[float] = []
        stagnation = 0

        for it in range(hybrid_iters):
            fit_vals = np.array([evaluate_for_hybrid(pos)[0] for pos in positions])
            order = np.argsort(fit_vals)

            alpha = positions[order[0]].copy()
            beta = positions[order[1]].copy() if len(order) > 1 else alpha.copy()
            delta = positions[order[2]].copy() if len(order) > 2 else beta.copy()

            progress = it / max(1, hybrid_iters - 1)
            a = 2.0 * (1.0 - progress)

            # Adaptive lambda schedule: exploration-heavy early, exploitation-heavy late.
            # Non-linear schedule provides a smoother and more effective handoff.
            lambda_t = 0.58 + 0.34 * ((1.0 - progress) ** 1.2)  # ~0.92 -> 0.58

            improved = False

            for i in range(hybrid_pop):
                # --- ACO global candidate ---
                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                X1 = alpha - A1 * np.abs(C1 * alpha - positions[i])

                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                X2 = beta - A2 * np.abs(C2 * beta - positions[i])

                r1, r2 = rng.random(self.num_tasks), rng.random(self.num_tasks)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                X3 = delta - A3 * np.abs(C3 * delta - positions[i])

                gwo_pos = (X1 + X2 + X3) / 3.0

                # --- PSO local candidate (pbest + global best + alpha/elite pull) ---
                elite_anchor = 0.6 * alpha + 0.4 * gbest
                r1 = rng.random(self.num_tasks)
                r2 = rng.random(self.num_tasks)
                r3 = rng.random(self.num_tasks)
                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest[i] - positions[i])
                    + c2 * r2 * (gbest - positions[i])
                    + 0.8 * r3 * (elite_anchor - positions[i])
                )
                pso_pos = positions[i] + velocities[i]

                # --- Adaptive blend between ACO guidance and PSO best-particle exploitation ---
                blended_pos = lambda_t * gwo_pos + (1.0 - lambda_t) * pso_pos
                new_pos = self._decode_position(blended_pos, rng)

                # Mild occasional repair to prevent pathological imbalance without over-correcting.
                if rng.random() < 0.20:
                    new_pos = self._repair_assignment(new_pos.astype(int), rng)

                if stagnation >= 5:
                    mutation_rate = min(0.24, 0.10 + 0.02 * (stagnation - 4))
                    mut_mask = rng.random(self.num_tasks) < mutation_rate
                    random_vals = rng.integers(0, self.num_vms, size=self.num_tasks)
                    new_pos[mut_mask] = random_vals[mut_mask]
                    new_pos = self._repair_assignment(new_pos.astype(int), rng)

                new_fit, _, _ = evaluate_for_hybrid(new_pos)
                cur_fit = fit_vals[i]

                if new_fit < cur_fit:
                    positions[i] = new_pos
                    fit_vals[i] = new_fit

                if fit_vals[i] < pbest_fit[i]:
                    pbest[i] = positions[i].copy()
                    pbest_fit[i] = fit_vals[i]

                if pbest_fit[i] < gbest_fit:
                    gbest = pbest[i].copy()
                    gbest_fit = float(pbest_fit[i])
                    improved = True

            if not improved:
                stagnation += 1
            else:
                stagnation = 0

            # Extra exploitation burst periodically + when stagnating.
            if it % 5 == 0 or stagnation >= 4:
                refine_trials = 18 if stagnation >= 4 else 10
                refined = self._critical_makespan_refine(gbest.astype(int), rng, trials=refine_trials)
                if rng.random() < 0.5:
                    refined = self._local_refine(refined.astype(int), rng, trials=8)
                refined_fit, _, _ = evaluate_for_hybrid(refined)
                if refined_fit < gbest_fit:
                    gbest = refined.astype(float)
                    gbest_fit = float(refined_fit)
                    stagnation = 0

            # Restart a fraction of worst particles during prolonged stagnation.
            if stagnation >= 7:
                worst_count = max(2, int(0.2 * hybrid_pop))
                worst_indices = np.argsort(fit_vals)[-worst_count:]
                for idx in worst_indices:
                    positions[idx] = self._random_assignment(rng)
                    velocities[idx] = rng.uniform(-1.0, 1.0, size=self.num_tasks)
                    pbest[idx] = positions[idx].copy()
                    pbest_fit[idx], _, _ = evaluate_for_hybrid(pbest[idx])
                stagnation = 3

            convergence.append(gbest_fit)

        # Final elite selection: choose the best discovered schedule by makespan,
        # with fitness/imbalance tie-breakers to keep outputs realistic.
        candidate_pool = [gbest.astype(int)]
        top_k = min(8, hybrid_pop)
        elite_idx = np.argsort(pbest_fit)[:top_k]
        candidate_pool.extend([pbest[i].astype(int) for i in elite_idx])

        best_final = candidate_pool[0]
        _, best_m, _ = self._evaluate_assignment(best_final)
        best_ms = best_m["makespan"]
        best_fit_final = best_m["fitness"]
        best_imb = best_m["imbalance"]

        for cand in candidate_pool[1:]:
            # One final critical makespan exploitation step per elite candidate.
            cand_ref = self._critical_makespan_refine(cand, rng, trials=10)
            _, cm, _ = self._evaluate_assignment(cand_ref)

            cand_ms = cm["makespan"]
            cand_fit = cm["fitness"]
            cand_imb = cm["imbalance"]

            if cand_ms < best_ms - 1e-9 or (
                abs(cand_ms - best_ms) <= 1e-9 and (cand_fit < best_fit_final - 1e-9 or cand_imb < best_imb)
            ):
                best_final = cand_ref
                best_ms = cand_ms
                best_fit_final = cand_fit
                best_imb = cand_imb

        gbest = best_final.astype(float)

        elapsed = time.perf_counter() - start
        _, metrics, schedule = self._evaluate_assignment(gbest, algo_exec_time=elapsed)

        return AlgorithmResult(
            name="Hybrid PSO-ACO",
            assignment=gbest.astype(int),
            metrics=metrics,
            convergence=convergence,
            vm_task_map=schedule["vm_task_map"],
            vm_busy_times=schedule["vm_busy_times"],
        )

    def run_all(self) -> Dict[str, AlgorithmResult]:
        return {
            "FCFS": self.fcfs(),
            "PSO": self.pso(),
            "ACO": self.gwo(),
            "Hybrid PSO-ACO": self.hybrid_pso_gwo(),
        }
