# chemEdesk — Fritzing for Chemical Engineering

**chemEdesk** is a browser-based, differentiable chemical engineering plant simulator and multiphase transport digital twin powered by **NVIDIA Warp**, **FastAPI**, **Drawflow.js**, and **Plotly.js**.

Just as Fritzing lets electronics learners wire breadboards and immediately understand circuits, `chemEdesk` lets chemical engineering students and engineers drag-and-drop unit operations onto an interactive CAD canvas, wire process pipes, and see **live stream compositions, phase states, pinch curves, McCabe–Thiele diagrams, Sankey flows, and gradient-based Goal-Seek sizing**—without commercial simulator lock-in or heavy frontend build toolchains.

---

## Table of Contents
1. [Architecture & Repository Structure](#1-architecture--repository-structure)
2. [How Flow Is Processed End-to-End](#2-how-flow-is-processed-end-to-end)
3. [How NVIDIA Warp Powers the Physics Engine](#3-how-nvidia-warp-powers-the-physics-engine)
4. [Differentiable Optimization (`wp.Tape()` Goal-Seek)](#4-differentiable-optimization-wptape-goal-seek)
5. [How chemEdesk Makes Chemical Engineering Easier for Beginners](#5-how-chemedesk-makes-chemical-engineering-easier-for-beginners)
6. [Quickstart & Local Setup](#6-quickstart--local-setup)
7. [REST API Reference](#7-rest-api-reference)
8. [Verification Suite & Colab GPU Benchmark](#8-verification-suite--colab-gpu-benchmark)

---

## 1. Architecture & Repository Structure

The stack uses **Python 3.11+**, **FastAPI**, **Pydantic v2**, **Uvicorn**, **NumPy**, **SciPy**, and **NVIDIA Warp (`warp-lang`)** on the backend, paired with a zero-build single-page frontend (`static/`) consuming **Drawflow.js** and **Plotly.js** via CDN.

```text
chemEdesk/
├── app.py                              # FastAPI server, static file mount & REST API (/api/*)
├── GEMINI.md                           # Architecture, autodiff, UI & verification invariants
├── pyproject.toml                      # Pytest configuration (pythonpath, testpaths)
├── requirements.txt                    # Python dependencies (warp-lang, fastapi, uvicorn, etc.)
├── .gitignore                          # Excludes .venv/, .warp_cache/, __pycache__/, .pytest_cache/
├── src/
│   ├── __init__.py                     # Package marker
│   ├── warp_runtime.py                 # Device-agnostic wp.init() + local .warp_cache isolation
│   ├── thermo.py                       # 13-species database, Antoine VLE, Watson h_fg, Henry & LLE
│   ├── warp_hx.py                      # @wp.kernel 1D Multiphase Heat Exchanger + wp.Tape Goal-Seek
│   ├── warp_mt.py                      # @wp.kernel 1D Two-Phase Mass Transfer + wp.Tape Goal-Seek
│   └── flowsheet.py                    # Drawflow compiler, 9 unit ops, Wegstein recycle & 4 presets
├── static/
│   ├── index.html                      # Dark-mode 3-pane CAD studio shell (Drawflow + Plotly CDNs)
│   ├── styles.css                      # Blueprint grid, color-coded ports, stream pills & ratio bars
│   └── app.js                          # Drag/drop PFD editor, SVG icons, overlays & Plotly charts
├── tests/
│   ├── test_physics.py                 # Analytical LMTD, Kremser/NTU, closure & autodiff tests
│   └── test_flowsheet.py               # FastAPI TestClient, 4 presets, Wegstein & Goal-Seek tests
└── notebooks/
    └── colab_gpu_benchmark.ipynb       # Google Colab T4 CUDA GPU vs. NumPy CPU batch benchmark
```

### Module Responsibilities

| File | Core Symbols | Purpose |
| :--- | :--- | :--- |
| [`app.py`](app.py) | `app`, `api_health`, `api_presets`, `api_simulate`, `api_goal_seek` | Serves the CAD UI (`/`, `/static/*`, `/favicon.ico`) and REST endpoints. |
| [`src/warp_runtime.py`](src/warp_runtime.py) | `DEVICE`, `CACHE_DIR`, `wp` | Sets workspace-local `.warp_cache`, calls `wp.init()`, and selects `"cuda:0"` if CUDA is available else `"cpu"`. |
| [`src/thermo.py`](src/thermo.py) | `SPECIES_DB`, `p_sat_bar`, `t_sat_K`, `saturation_enthalpies_J_kg`, `henry_constant_bar`, `lle_distribution_params`, `vle_k_value`, `stream_phase_and_enthalpy` | Curated thermophysical, phase-change, Henry's Law, LLE, and shortcut VLE correlations for 13 industrial species. |
| [`src/warp_hx.py`](src/warp_hx.py) | `HXConfig`, `HXResult`, `solve_hx`, `solve_hx_batch`, `compute_hx_sensitivity_wp`, `goal_seek_hx` | Batched `wp.float64` specific-enthalpy `h(z)` heat exchanger solver with smooth phase transitions and `wp.Tape()` sizing. |
| [`src/warp_mt.py`](src/warp_mt.py) | `MTConfig`, `MTResult`, `solve_mt`, `solve_mt_batch`, `compute_mt_sensitivity_wp`, `goal_seek_mt` | Batched `wp.float64` counter-current absorption/extraction solver with Danckwerts axial dispersion, nonlinear isotherms, and `wp.Tape()` sizing. |
| [`src/flowsheet.py`](src/flowsheet.py) | `StreamState`, `compile_graph`, `compile_and_solve_flowsheet`, `run_flowsheet_goal_seek`, `STARTER_PRESETS` | Compiles Drawflow graphs, tears recycle loops with bounded Wegstein acceleration, runs all 9 unit operations, and builds Sankey links. |
| [`static/app.js`](static/app.js) | `initApp`, `runSimulation`, `runGoalSeek`, `renderStreamOverlays`, `renderEquipmentPlots`, `renderSummaryTab` | Hydrates inline SVG PFD blocks, renders live pipe ratio bars, and plots Plotly charts strictly after real runs. |

---

## 2. How Flow Is Processed End-to-End

Every simulation begins with the live visual flowsheet on the Drawflow canvas (`editor.export()`), ensuring there is **zero precomputed or fake data**—every number displayed in the UI comes from an actual backend solve.

```mermaid
flowchart LR
    UI["Drawflow Canvas (editor.export)"] --> API["POST /api/simulate"]
    API --> PARSE["compile_graph (DFS Tear Edges + Kahn Topo Sort)"]
    PARSE -->|"Open Flowsheet"| PASS["Single Topological Pass"]
    PARSE -->|"Recycle Loop Detected"| WEG["Damped Wegstein Loop Solver"]
    PASS --> OPS["9 Unit Operations (StreamState)"]
    WEG --> OPS
    OPS -->|"HX Block"| WHX["NVIDIA Warp solve_hx"]
    OPS -->|"MT Block"| WMT["NVIDIA Warp solve_mt"]
    WHX --> BAL["Plant Mass/Energy Closure & Sankey Links"]
    WMT --> BAL
    OPS --> BAL
    BAL --> RESP["JSON Response -> Pipe Overlays + Plotly Charts"]
```

### Step-by-Step Execution Pipeline

1. **Graph Extraction & Drawflow Port Normalization (`compile_graph`):**
   - Extracts nodes and port wiring from the exported Drawflow JSON (`drawflow.Home.data`).
   - Normalizes Drawflow's connection schema (where target input ports are stored under `"output"` inside `outputs.*.connections`) into typed `EdgeSpec` links (`src_node:src_port->dst_node:dst_port`).
2. **Cycle Detection & Topological Ordering:**
   - Runs Depth-First Search (DFS) starting from `feed` nodes while tracking the active recursion stack. Any back-edge pointing to a node on the stack is flagged as a **tear edge** (`is_tear = True`).
   - Runs **Kahn's topological sort** on all non-tear edges to determine the exact upstream-to-downstream execution order (`topo_order`).
3. **Stream Representation (`StreamState`):**
   - Every pipe carries a `StreamState` containing per-species molar flowrates (`species_molar_kmol_h`), temperature (`T_K`), pressure (`P_bar`), and optional `vapor_fraction` / `enthalpy_J_kg`.
   - Provides exact conversions between molar (`kmol/h`, `mol%`) and mass (`kg/h`, `kg/s`, `wt%`) bases, ideal-gas volumetric flow ($F_V = \dot{n} R T / P$) for gas absorbers, and mixture-density liquid volumetric flow ($F_L = \dot{m} / \rho_{\text{mix}}$) for liquid streams.
4. **Unit Operation Evaluation (`_eval_unit_op`):**
   - **`feed`**: Normalizes user-specified mole fractions across the 13 curated species and emits `output_1`.
   - **`sink`**: Terminal product collector tracking outlet molar/mass flows and compositions.
   - **`mixer`**: Sums species molar flows exactly across all connected inlets, sets $P_{\text{out}} = \min(P_{\text{in}})$, and computes a heat-capacity-weighted outlet temperature.
   - **`splitter`**: Splits an inlet stream into connected output ports (`output_1`, `output_2`, …) according to normalized `split_ratios` while preserving intensive state ($T, P, x$).
   - **`heater`**: Heater/Cooler/Pump adjusting $T_{\text{out}}$ and $P_{\text{out}}$ and reporting thermal duty $\dot{Q} = \dot{m}(h_{\text{out}} - h_{\text{in}})$.
   - **`reactor`**: Conversion reactor applying user stoichiometry and fractional conversion of `key_reactant`, automatically clamping reaction extent by any limiting co-reactant so species flows never go negative, and reporting $\Delta H_{\text{rxn}}$ thermal duty.
   - **`flash`**: VLE Flash Separator computing species $K_i(T, P)$ via `vle_k_value` (Raoult's Law for condensables + Wilson/Henry supercritical correlation for permanent gases like $\text{CO}$, $\text{H}_2$, $\text{N}_2$) and solving the **Rachford–Rice** equation via 52-step bisection on $\beta \in [0, 1]$ with exact species conservation.
   - **`hx`**: Builds an `HXConfig` from real upstream `StreamState` inlets and invokes `src.warp_hx.solve_hx`.
   - **`mt_contactor`**: Converts upstream streams to volumetric flows $(F_1, F_2)$ and inlet solute concentrations $(C_{1,\text{in}}, C_{2,\text{in}})$ in $\text{mol/m}^3$, invokes `src.warp_mt.solve_mt`, and transfers the exact Warp-computed solute molar flux $\Delta \dot{N}_{\text{sol}}$ between phases.
5. **Damped Wegstein Recycle Convergence:**
   - When `tear_edges` exist (such as the 90% vapor recycle loop in `methanol_recycle_plant`), `compile_and_solve_flowsheet` initializes tear guesses to zero flow and iterates topological passes until $\max_i \frac{|g_i - x_i|}{\max(|g_i|, |x_i|, 10^{-6})} < 10^{-6}$.
   - Updates each component using bounded Wegstein acceleration ($s = \frac{\Delta g}{\Delta x}$, $q = \text{clamp}(\frac{s}{s-1}, -4.0, 0.5)$, $x_{k+1} = q x_k + (1 - q) g_k$), achieving convergence on the methanol synthesis loop in **22 iterations** (`recycle_max_rel_err < 1e-6`).
6. **Global Conservation & Sankey Generation:**
   - Computes `mass_balance_rel_error = |Feed_kg_h - Product_kg_h| / max(Feed_kg_h, Product_kg_h)` and generates per-species, color-coded Sankey links across every pipe edge.

---

## 3. How NVIDIA Warp Powers the Physics Engine

### Device-Agnostic Kernel Execution
In [`src/warp_runtime.py`](src/warp_runtime.py), Warp is initialized once at import time:

```python
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
```

- **Locally (Windows/Linux without CUDA):** Warp's embedded LLVM JIT compiles every `@wp.kernel` to native vectorized CPU machine code, storing compiled binaries in `<repo>/.warp_cache/`.
- **On GPU (e.g., Google Colab NVIDIA T4):** The exact same `@wp.kernel` code compiles to CUDA PTX via NVRTC and runs across thousands of parallel threads with zero code modifications.
- **Native Batched Design Sweeps:** Both `solve_hx_batch` and `solve_mt_batch` allocate `(B, N+1)` `wp.float64` arrays so `B` independent heat exchangers or columns (`512–2,048` designs) execute simultaneously in a single GPU launch.

### Multiphase Heat Exchanger (`src/warp_hx.py`)
Solving temperature $T(z)$ directly across boiling or condensing boundaries creates infinite $C_p$ spikes or discontinuous derivatives. Instead, `warp_hx.py` solves **specific enthalpy $h(z)$** in `kJ/kg` (`wp.float64`) on $N$ finite-volume cells:

- **Smooth $C^\infty$ Phase Transitions (`temp_from_h`, `dtemp_dh`):**
  Uses overflow-safe `softplus64(u, delta)` to blend subcooled liquid, saturated two-phase boiling/condensing ($T_{\text{sat}}$ with tiny $\varepsilon_{\text{glide}} = 0.01\text{ K}$ regularization), and superheated vapor so $\frac{dT}{dh} > 0$ everywhere—while preserving machine-exact linear behavior deep in single-phase zones.
- **Zone-Switching Heat Transfer Coefficient & Fouling (`u_effective_kW_m2K`):**
  Blends single-phase $U_{1\phi}$ and two-phase boiling/condensing $U_{2\phi}$ via smooth parabolic indicator $\phi_{2\phi}(x) = 4x(1 - x)$, combined in series with wall fouling resistance $R_f$:
  $$U_{\text{eff}}(x_h, x_c) = \frac{1}{\frac{1}{U_{\text{clean}}(x_h, x_c)} + R_f}$$
- **Coupled Trapezoidal Cell Flux (`cell_flux_hx`):**
  Two alternating kernels (`hx_hot_sweep_kernel` and `hx_cold_sweep_kernel`) compute the coupled two-stream trapezoidal heat duty $dq_j$ via unrolled Newton steps, enforcing energy balance closure typically below $10^{-10}$–$10^{-14}$ relative error.
- **Thermodynamic Guardrails:**
  Detects $\Delta T_{\min} \le 0\text{ K}$ (`HX_TEMP_CROSS`) and tight pinch $\Delta T_{\min} < 3\text{ K}$ (`HX_TIGHT_PINCH`) and emits structured warnings along with `T-Q` composite pinch data.

### Two-Phase Mass Transfer Contactor (`src/warp_mt.py`)
`warp_mt.py` solves coupled 1D counter-current transport for both **Gas-Liquid Absorption** and **Liquid-Liquid Extraction**:

- **Conservative Telescoping Danckwerts Dispersion:**
  `mt_phase1_sweep_kernel` and `mt_phase2_sweep_kernel` discretize advection + axial dispersion ($D_{\text{ax},1}, D_{\text{ax},2} \ge 0$) with Danckwerts inlet/outlet boundary conditions so the telescoping flux sum satisfies exact global solute conservation $\sum_j \Delta N_j = F_1(C_{1,\text{in}} - C_{1,\text{out}}) = F_2(C_{2,\text{out}} - C_{2,\text{in}})$ at any Peclet number—and reduces to 2nd-order trapezoidal plug flow when $D_{\text{ax}} = 0$.
- **Linear & Nonlinear Equilibrium Isotherms (`isotherm_c1_star`):**
  Supports Linear ($C_1^* = m C_2$), Convex Quadratic ($C_1^* = m C_2 + \alpha_{\text{nl}} C_2^2$), and Saturating Langmuir isotherms, plus `MT_MIN_SOLVENT_VIOLATION` / `MT_EQUILIBRIUM_PINCH` warnings when capacity ratio $A = \frac{F_2}{m F_1} < 1.0$.

---

## 4. Differentiable Optimization (`wp.Tape()` Goal-Seek)

Instead of treating physics solvers as black boxes requiring slow finite-difference perturbations, `chemEdesk` differentiates **directly through the iterative Warp kernels** using reverse-mode automatic differentiation (`wp.Tape()`):

1. **Strict Static Single Assignment (SSA) for `wp.Tape()`:**
   - During untaped forward inference (`record_tape=False`), sweeps reuse 2 ping-pong `(B, N+1)` buffers for minimal memory footprint.
   - During taped autodiff (`record_tape=True`), `_run_hx_forward_batch` and `_run_mt_forward_batch` allocate a chain of `n_sweeps + 1` distinct `(B, N+1)` buffers, unroll local Newton updates into pure SSA `@wp.func` calls (`cell_flux_hx_step`, `mt_newton_step`), and index spatial nodes directly (`h_hot_next[b, j]`, `c1_next[b, j]`, `c2_next[b, j]`) without mutating loop-carried scalars.
   - This yields **$\sim 10^{-10}$ relative gradient agreement** with central finite differences.
2. **Eliminating Zero-Gradient Dead Zones (`quality_diff_leaky`):**
   - If a user asks Goal-Seek for an outlet vapor quality $x_{\text{out}} = 0.25$ starting from a deep subcooled liquid ($x = 0.0$), standard clamped quality has $\frac{\partial x}{\partial \theta} = 0$. `quality_diff_leaky` adds a smooth $0.15$ leaky slope outside $[0, 1]$ while keeping its exact zero-residual root at $h_{\text{target}} = h_f + x_{\text{target}} h_{fg}$, so gradients remain non-zero everywhere.
3. **Damped Gauss–Newton + Backtracking Line Search (`goal_seek_hx`, `goal_seek_mt`):**
   - Backpropagates `pred_wp` via `tape.backward(loss=pred_wp)` to obtain exact $\frac{\partial y}{\partial \theta}$ in a single reverse pass, applies a trust-region-clamped Newton step $\Delta \theta = -\frac{r}{\partial y / \partial \theta}$ with Armijo-style backtracking inside physical bounds, and automatically scales upstream feed flows in `run_flowsheet_goal_seek` when solving for coolant (`m_dot_cold`) or solvent (`solvent_flow`) rates.

---

## 5. How chemEdesk Makes Chemical Engineering Easier for Beginners

| Challenge in Traditional Simulators | How `chemEdesk` Solves It |
| :--- | :--- |
| **Blank-page intimidation & cryptic setup** | **4 One-Click Rookie Starter Plants** load pre-wired, physically realistic flowsheets covering phase change, gas scrubbing, liquid extraction, and reactor recycle loops. |
| **Invisible pipe compositions** | Every pipe renders a live midpoint **telemetry pill** showing molar flow, temperature, phase badge (`L` / `V` / `2-Phase`), and a **color-coded stacked mole-ratio bar** so beginners visually watch $\text{CO}_2$ or $\text{C}_5\text{H}_5\text{N}$ migrate between streams. |
| **Confusing unit connections** | Distinct inline SVG PFD symbols paired with warm/cool port color coding (`Hot / Rich Feed / Vapor` in orange vs. `Cold / Solvent / Liquid` in cyan) prevent backwards wiring. |
| **Manual trial-and-error sizing** | Built-in **Warp `wp.Tape()` Goal-Seek** lets beginners specify the desired outlet temperature, vapor quality, or removal % and automatically solves for tube length, column height, or solvent flowrate in a few iterations. |
| **Pinch & Second-Law blind spots** | Instead of silently returning impossible numbers, thermodynamic guardrails flag `HX_TEMP_CROSS`, `HX_TIGHT_PINCH`, and `MT_MIN_SOLVENT_VIOLATION` with exact pinch location $z$ and approach/driving-force diagnostics. |
| **Disconnected theory vs. plots** | Clicking an HX opens axial $T(z)$/$x(z)$ with phase-zone shading and $T\text{-}Q$ composite pinch curves; clicking a Column opens $C_1(z)/C_2(z)$ and an interactive McCabe–Thiele diagram; the Plant Summary tab builds a live component Sankey diagram. |
| **Zero fake data on startup** | Charts and overlays remain completely empty until the user clicks **▶ Run Simulation**, reinforcing cause-and-effect between process changes and simulated outputs. |

### Included 4 Rookie Starter Plants

1. **Steam Condenser & Subcooler (`steam_condenser`)** — Condenses $125\,^\circ\text{C}$ superheated steam ($0.25\text{ kg/s}$) across vapor quality $x: 1.0 \to 0.0$ into subcooled water; preconfigured for `wp.Tape()` Goal-Seek to $T_{\text{hot,out}} = 65\,^\circ\text{C}$ via tube length $L$.
2. **CO2 Gas Scrubbing Column (`co2_scrubber`)** — Scrubs $15\text{ mol\%}$ $\text{CO}_2$ flue gas counter-currently with lean aqueous solvent under axial dispersion; demonstrates gas-phase composition shift and Goal-Seek to $90\%$ removal via column height $H$.
3. **Pyridine–Chlorobenzene Extractor (`pyridine_extractor`)** — Liquid–liquid extraction of Pyridine ($\text{C}_5\text{H}_5\text{N}$) from Chlorobenzene ($\text{C}_6\text{H}_5\text{Cl}$) into Water with a convex nonlinear isotherm; deliberately exhibits an `MT_MIN_SOLVENT_VIOLATION` equilibrium pinch ($A = 0.863 < 1.0$) that can be resolved via Goal-Seek on `solvent_flow`.
4. **Reactor + Flash + Recycle/Purge Plant (`methanol_recycle_plant`)** — Synthesizes Methanol ($\text{CO} + 2\,\text{H}_2 \to \text{CH}_3\text{OH}$) at $250\,^\circ\text{C}$, $50\text{ bar}$ ($28\%$ single-pass CO conversion), cools and flashes at $35\,^\circ\text{C}$ to recover $>95\text{ mol\%}$ liquid methanol, recycles $90\%$ of unreacted syngas via damped Wegstein iteration, and purges $10\%$ to prevent $\text{N}_2$ inert buildup.

---

## 6. Quickstart & Local Setup

### Prerequisites
- **Python 3.11+** (verified on Python 3.14.6 Windows AMD64)
- Optional: NVIDIA CUDA GPU (automatically detected on Linux/Colab; CPU LLVM JIT works out of the box with no external compiler needed)

### Installation & Launch

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI + static UI server
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in Chrome/Edge/Firefox, pick a starter plant from the dropdown (or drag blocks from the left palette), and click **▶ Run Simulation**.

---

## 7. REST API Reference

| Method & Path | Request Body / Params | Response Summary |
| :--- | :--- | :--- |
| `GET /` | — | Serves `static/index.html`. |
| `GET /api/health` | — | Returns `status`, active Warp `device` (`cpu`/`cuda:0`), `warp_version`, and all 13 curated species with properties & hex colors. |
| `GET /api/presets` | — | Returns all 4 starter plants with Drawflow graphs and recommended Goal-Seek targets. |
| `GET /api/presets/{preset_id}` | Path `preset_id` | Returns a single starter plant preset (or HTTP 404). |
| `POST /api/simulate` | `{ "drawflow": {...} }` or `{ "preset_id": "..." }` | Compiles graph, runs topological/Wegstein solver + Warp units, and returns `nodes`, `streams`, `plant_summary`, `sankey`, `warnings`, `device`, and `solve_time_ms`. |
| `POST /api/goal-seek` | `{ "drawflow": {...}, "node_id": "3", "vary_param": "...", "target_metric": "...", "target_value": 65.0 }` | Runs `wp.Tape()` Goal-Seek on the selected `hx` or `mt_contactor`, updates the flowsheet/upstream feed, re-simulates, and returns `{ goal_seek, updated_drawflow, simulation }`. |

---

## 8. Verification Suite & Colab GPU Benchmark

### Running Automated Tests
```powershell
pytest -v
```

All **19 automated tests** across [`tests/test_physics.py`](tests/test_physics.py) and [`tests/test_flowsheet.py`](tests/test_flowsheet.py) verify:
- **Curated Thermodynamics:** All 13 species, water saturation temperature/latent heat, Henry/LLE correlations, and mole $\leftrightarrow$ mass round-trips.
- **Single-Phase Counter-Current HX:** Matches analytical $\varepsilon\text{-NTU}$ / LMTD within `< 0.5%` across $C_r \in \{0.5, 0.75, 1.0\}$ with energy closure `< 1e-4`.
- **Multiphase Condensing & Boiling HX:** Smoothly tracks vapor quality $x: 1.0 \to 0.0$, zone-switching $U(x)$, fouling sensitivity, pinch warnings, and energy closure `< 1e-3`.
- **Linear Absorption & Extraction:** Matches analytical Colburn NTU / Kremser equations within `< 0.5%` across $\lambda \in \{0.667, 1.0, 1.25\}$, plus axial dispersion & minimum solvent guardrails.
- **Autodiff & `wp.Tape()` Goal-Seek:** Finite-difference gradient verification (`< 1%` error) and convergence on HX (`T_hot_out_C = 65.0`, `x_hot_out = 0.25`) and MT (`removal_pct = 90.0` via height & solvent flow) within `< 0.5%`.
- **Full Flowsheet & API Verification:** Global mass balance closure `< 1e-4` across all 4 starter plants, Wegstein recycle convergence (`recycle_max_rel_err < 1e-5`) and inert $\text{N}_2$ balance on `methanol_recycle_plant`, end-to-end `/api/goal-seek`, and static UI serving.

### Google Colab T4 GPU Batch Benchmark
Open [`notebooks/colab_gpu_benchmark.ipynb`](notebooks/colab_gpu_benchmark.ipynb) in Google Colab, select a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`), and run all cells to clone this repository, confirm `DEVICE == "cuda:0"`, benchmark parallel batches (`B = 64` to `2,048` simultaneous HX and MT designs) against sequential NumPy CPU baselines, and export `warp_gpu_benchmark.png`.
