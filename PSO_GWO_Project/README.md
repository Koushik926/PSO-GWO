# Performance Enhancement of Cloud Task Scheduling using Hybrid Particle Swarm Optimization and Grey Wolf Optimization

## 1) Project Objective
This project simulates cloud task scheduling over multiple virtual machines (VMs) and compares four algorithms:

1. **FCFS (First Come First Serve)**
2. **PSO (Particle Swarm Optimization)**
3. **ACO (Ant Colony Optimization)**
4. **Hybrid PSO-ACO (Proposed Algorithm)**

The goal is to demonstrate that the **Hybrid PSO-ACO** improves scheduling quality by reducing makespan and improving resource balance/utilization.

---

## 2) Why this project is important (Viva-friendly)
In cloud computing, efficient task scheduling directly affects:
- user-perceived latency,
- provider infrastructure cost,
- system throughput and scalability.

Metaheuristic optimization is useful because cloud scheduling is a large combinatorial problem where exact methods become expensive.

- **PSO** is strong for fast exploitation (refinement around good solutions).
- **ACO** is strong for exploration (global search using pheromone-inspired search dynamics).
- **Hybrid PSO-ACO** combines both strengths and adds adaptive blending + diversity mutation to avoid stagnation.

---

## 3) Tech Stack
- Python 3.11+
- Streamlit
- NumPy, Pandas
- Matplotlib, Seaborn, Plotly
- SciPy (t-test)
- OpenPyXL (Excel export)

---

## 4) Project Structure

```text
PSO_GWO_Project/
│── app.py
│── algorithms.py
│── metrics.py
│── simulator.py
│── utils.py
│── requirements.txt
│── README.md
│── assets/
│── outputs/
│── charts/
```

---

## 5) Features Implemented
- Configurable cloud simulation parameters from sidebar.
- Random reproducible task/VM generation with seed control.
- Algorithm comparison across:
  - Makespan
  - Throughput
  - Average Waiting Time
  - Resource Utilization
  - Load Balance Index
  - Response Time
  - Algorithm Execution Time
- Interactive charts:
  - Makespan bar chart
  - Throughput bar chart
  - Utilization bar chart
  - Convergence curves
  - Task distribution pie chart
  - VM load heatmap
- 30-run experimental mode with:
  - **mean ± std** summary
  - **t-test** (Hybrid vs other algorithms)
- Report export:
  - CSV
  - Excel
  - Summary text
- Auto-saving files to `outputs/` and `charts/`.

---

## 6) Installation
From inside `PSO_GWO_Project`:

```bash
pip install -r requirements.txt
```

---

## 7) Run

```bash
streamlit run app.py
```

---

## 8) Input Parameters (UI)
- Number of VMs (2–20)
- Number of Tasks (50/100/200/500/800/1000)
- VM Capacity (MIPS)
- Population Size
- Iterations
- Random Seed
- Run Mode:
  - Single Run
  - 30 Experimental Runs

---

## 9) Algorithm Notes
### FCFS
Baseline scheduler that assigns tasks in arrival sequence.

### PSO
Discrete particle representation where each dimension maps a task to a VM index.

### ACO
Wolf population guided by alpha, beta, and delta with standard coefficient updates.

### Hybrid PSO-ACO
- ACO-guided exploration,
- PSO velocity-based exploitation,
- adaptive blend factor \(\lambda\) decreasing from 0.9 to 0.4,
- diversity mutation during stagnation,
- periodic local refinement.

---

## 10) Output Files
Generated at runtime:
- `outputs/results.csv`
- `outputs/results.xlsx`
- `outputs/summary.txt`
- chart images in `charts/`

---

## 11) Screenshot Placeholders
- Add dashboard screenshot here.
- Add convergence plot screenshot here.
- Add statistical analysis screenshot here.

---

## 12) Future Scope
- Integrate real cloud traces (Google cluster/workload datasets).
- Add SLA-aware and energy-aware objectives.
- Add multi-objective Pareto optimization (e.g., NSGA-II + hybrid metaheuristics).
- Deploy as a hosted web app with persistent experiment tracking.

---

## 13) Academic Note
This project is designed for final-year/college demonstration and viva. The code is modular, reproducible, and includes interpretable metrics and statistical validation.
