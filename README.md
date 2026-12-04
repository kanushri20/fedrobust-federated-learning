<h1 align="center">🛡️ FedRobust</h1>
<p align="center"><b>A research workbench for federated learning under non-IID data, unreliable clients and limited bandwidth.</b><br>
Simulator · six optimizers · communication modelling · live dashboard · reproducible benchmarks</p>

<p align="center"><img src="docs/img/01_overview.png" alt="FedRobust dashboard overview" width="900"></p>

---

## Contents
[Why](#why-fedrobust) · [Features](#features) · [Demo](#demo) · [Results](#example-results) · [Quick start](#quick-start) · [Usage](#usage) · [Architecture](#architecture) · [Algorithms](#algorithms) · [Configuration](#configuration) · [Project layout](#project-layout) · [Testing](#testing-and-reproducibility) · [Documentation](#documentation) · [Limitations](#limitations) · [Roadmap](#roadmap) · [References](#references)

## Why FedRobust
Federated learning trains one model across many clients without centralising their data. In practice three things go wrong: client data are **non-IID** (clients drift apart), **bandwidth** is scarce, and clients are **unreliable or adversarial**. FedRobust lets you create each of those conditions in a controlled way, run the standard optimizers side by side, and measure not just average accuracy but **worst-client accuracy**, communication cost and robustness. All aggregation algorithms are implemented from scratch in PyTorch so every detail is inspectable.

## Features
| Area | What you get |
|---|---|
| **Simulator** | Independent client datasets, local SGD, server aggregation, partial participation, dropout, stragglers, late-joining clients, failed uploads with retries, round deadlines |
| **Non-IID data** | IID, Dirichlet label skew, quantity skew, feature skew, concept shift, mixed, noisy-label clients |
| **Optimizers** | FedAvg, FedProx, SCAFFOLD, FedNova, FedAdam and the proposed **FedHAA** (heterogeneity-aware adaptive aggregation) |
| **Communication** | Top-k sparsification, quantization (2–16 bit), error feedback, byte accounting, bandwidth/latency model |
| **Adversaries** | Byzantine clients (sign-flip, noise) with configurable fraction and strength |
| **Metrics** | Accuracy, macro-F1, balanced accuracy, per-client and worst-client accuracy, min:max ratio, rounds/MB to target, time, memory, paired t-test across seeds |
| **Dashboard** | Live Streamlit app with five tabs, downloadable HTML report and CSV logs |
| **Engineering** | YAML config with dotted overrides, seeded reproducibility, 17 automated tests, CLI, optional MLflow, CI workflow |

## Demo
Everything below is a real capture of the running dashboard (20 clients, Dirichlet α = 0.1, 20 % Byzantine clients, 30 rounds).

**Experiment configuration (sidebar)** — heterogeneity, training, communication and adversary controls; runs stream in live.

<p align="center"><img src="docs/img/00_sidebar.png" alt="Configuration sidebar" width="900"></p>

**Clients** — class distribution per client, per-round accuracy spread, and a pairwise comparison of loss, accuracy, sample count, aggregation weight and gradient similarity.

<p align="center"><img src="docs/img/02_clients.png" alt="Client monitoring" width="900"></p>

**Algorithm comparison** — side-by-side accuracy, loss, communication cost and worst-client curves with a metrics table.

<p align="center"><img src="docs/img/03_comparison.png" alt="Algorithm comparison" width="900"></p>

**Fairness & robustness** — worst-client accuracy, min:max ratio, per-client bars, and how much weight malicious clients receive.

<p align="center"><img src="docs/img/04_fairness.png" alt="Fairness and robustness" width="900"></p>

**Report** — download an HTML report and CSV logs of every round and client.

<p align="center"><img src="docs/img/05_report.png" alt="Report tab" width="900"></p>

## Example results
Setting: synthetic 10-class task, 20 clients, label skew α = 0.1, 20 % sign-flip Byzantine clients, 50 % participation, 30 rounds, **3 seeds** (mean ± std of final-round metrics; p-values are paired t-tests against FedAvg with only 3 seeds, so treat them as indicative).

| Algorithm | Accuracy | Macro-F1 | Worst-client acc. | Rounds to 70 % | p vs FedAvg |
|---|---|---|---|---|---|
| FedAvg | 0.595 ± 0.351 | 0.526 | 0.065 | 3.0 | – |
| FedProx | 0.593 ± 0.350 | 0.524 | 0.065 | 3.0 | 0.377 |
| SCAFFOLD | **0.977 ± 0.033** | 0.972 | **0.875** | 4.7 | 0.232 |
| FedNova | 0.690 ± 0.091 | 0.613 | 0.052 | 6.0 | 0.740 |
| FedAdam | 0.629 ± 0.218 | 0.599 | 0.054 | 3.5 | 0.757 |
| FedHAA (proposed) | 0.439 ± 0.271 | 0.370 | 0.000 | 3.0 | 0.245 |

**How to read this honestly**
- No difference is statistically significant with 3 seeds and very high variance; FedAvg even collapses late in one seed.
- **The proposed FedHAA did *not* outperform the baselines in this setting.** An earlier 2-seed, 12-round smoke run had favoured it, and this larger run contradicts that, which is exactly why multi-seed evaluation is built in. A plausible, *untested* explanation is that its divergence penalty also down-weights honest clients holding rare classes when α is small. Ablations (`algo.beta`, `algo.gamma`, `algo.cap`) are the next step.
- SCAFFOLD's lead is partly a simulation artefact: attackers corrupt the model delta but not SCAFFOLD's control-variate update, so SCAFFOLD is under a weaker attack than the others. Treat that row with caution.

Reproduce: `make demo` style run → `python run_experiment.py --seeds 3 --set data.alpha=0.1 system.byz_frac=0.2 train.rounds=30`.

## Quick start
```bash
git clone <your-repo-url> FedRobust && cd FedRobust
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test            # 17 tests
make app             # opens the dashboard at http://localhost:8501
```
Requires Python 3.10+. Streamlit ≥ 1.50. A GPU is not needed.

## Usage
**Dashboard** — pick algorithms and settings in the sidebar, press **Run experiment**; accuracy curves update every round. Use **Load saved runs** to open results written by the CLI.

**CLI benchmark**
```bash
# all six algorithms, 5 seeds, strong label skew
python run_experiment.py --seeds 5 --set data.alpha=0.1 train.rounds=40

# communication study: keep 10 % of coordinates at 8 bits
python run_experiment.py --algos fedavg --set comms.topk=0.1 comms.bits=8

# robustness study
python run_experiment.py --algos fedavg fedhaa --set system.byz_frac=0.2 system.dropout=0.3

# log to MLflow
python run_experiment.py --mlflow
```
Outputs go to `results/` (`<algo>_seed<N>.json`, `summary.csv`).

**As a library**
```python
from fedrobust import load_config, Simulator
cfg = load_config(overrides={"data.partition": "mixed", "train.rounds": 20})
history = Simulator(cfg, "fedprox").run()
print(history.rdf().tail())        # per-round metrics (DataFrame)
print(history.cdf().head())        # per-client log
```

## Architecture
```mermaid
flowchart LR
  D[Data + partition<br/>Dirichlet / skews] --> C[Clients<br/>local SGD]
  C --> K[Compression<br/>top-k, quantization,<br/>error feedback]
  K --> N[Network model<br/>latency, loss, retries,<br/>deadline]
  N --> S[Server<br/>aggregation rule]
  S -->|global model| C
  S --> M[Metrics + History]
  M --> UI[Streamlit dashboard<br/>HTML / CSV report]
```
One round: sample clients → broadcast model → local training (with FedProx/SCAFFOLD corrections) → optional attack → compress → simulated upload (failures, retries, deadline) → aggregate delivered updates → evaluate globally and per client.

## Algorithms
| Algorithm | Targets | Mechanism |
|---|---|---|
| FedAvg | baseline | sample-weighted mean of client updates |
| FedProx | client drift | proximal term μ/2‖w − wᵗ‖² in the local loss |
| SCAFFOLD | client drift | control variates correct each local gradient |
| FedNova | unequal local steps | normalise each update by its step count |
| FedAdam | slow/noisy progress | Adam-style server optimiser on the pseudo-gradient |
| **FedHAA** | heterogeneity, fairness, attacks | weight ∝ nᵏ^σ · exp(−β·div/median) · (1+loss/mean)^γ · reliability, capped |

FedHAA is a **research hypothesis** with no convergence proof. See [`docs/FedRobust_Technical.pdf`](docs/FedRobust_Technical.pdf) for the formulation.

## Configuration
All options live in [`configs/default.yaml`](configs/default.yaml); override any with dotted keys (`--set data.alpha=0.1`).

| Group | Key options |
|---|---|
| `data` | `partition` (iid/label/quantity/feature/concept/mixed), `alpha`, `n_clients`, `noisy_frac`, `concept_frac` |
| `train` | `rounds`, `frac`, `epochs`, `batch_size`, `lr`, `selection` (random/loss) |
| `algo` | `mu`, `server_lr`, `beta`, `gamma`, `size_power`, `cap` |
| `comms` | `topk`, `bits`, `error_feedback`, `bandwidth_mbps`, `latency_ms`, `fail_prob`, `retries`, `deadline_s` |
| `system` | `dropout`, `straggler_frac`, `join_frac`, `join_round`, `byz_frac`, `byz_attack`, `byz_scale` |

## Project layout
```
FedRobust/
├── app.py                  # Streamlit dashboard
├── run_experiment.py       # CLI benchmark (multi-seed, MLflow optional)
├── configs/default.yaml    # all parameters
├── fedrobust/
│   ├── data.py             # dataset + non-IID partitioning
│   ├── algorithms.py       # six aggregation rules
│   ├── simulator.py        # round loop, system effects, History
│   ├── compression.py      # top-k, quantization, byte accounting
│   ├── metrics.py          # classification, fairness, significance
│   ├── benchmark.py        # multi-seed runs + summary table
│   ├── viz.py, report.py   # Plotly figures, HTML report
├── tests/test_core.py      # 17 tests
├── docs/                   # technical PDF/LaTeX, teaching guide, slides, screenshots
└── Makefile, .github/workflows/ci.yml
```

## Testing and reproducibility
```bash
make test
```
Tests cover every partition mode, coverage/uniqueness of partitions, compression correctness, FedHAA weight validity and robustness, all six algorithms learning, bit-exact reproducibility for a fixed seed, and a combined stress scenario (dropout + late joiners + attackers + compression + failures). Seeds control data, system effects, model initialisation and batch order; every saved run stores its full configuration. CI runs the tests on each push.

## Documentation
- [`docs/FedRobust_Technical.pdf`](docs/FedRobust_Technical.pdf) – mathematics, algorithms, evaluation protocol, design (LaTeX source included)
- [`docs/FedRobust_Teaching_Guide.pdf`](docs/FedRobust_Teaching_Guide.pdf) – 10-module course from basics to research, with labs and quiz
- [`docs/FedRobust_Presentation.pptx`](docs/FedRobust_Presentation.pptx) – overview slides
- Rebuild the PDFs with `make docs` (needs a LaTeX installation).

## Limitations
- Data are a **synthetic** Gaussian-mixture task; conclusions need re-checking on real benchmarks (EMNIST, CIFAR-10, FEMNIST).
- Single-process simulation: time and bandwidth are modelled, not measured. Flower is not integrated yet.
- No formal privacy (differential privacy, secure aggregation).
- Attackers corrupt model deltas only; SCAFFOLD's control variates are neither attacked nor counted in traffic.
- Only two simple attacks; no comparison yet with Krum, trimmed mean or coordinate-wise median.
- Hyper-parameters are not tuned per algorithm in the example results.

## Roadmap
- [ ] Real datasets and a CNN model
- [ ] FedHAA ablations and sensitivity sweeps; theoretical bias analysis
- [ ] Robust-aggregation baselines (Krum, trimmed mean, median)
- [ ] Differential privacy and secure aggregation
- [ ] Flower backend for distributed execution; Dockerfile

## References
McMahan et al. 2017 (FedAvg) · Li et al. 2020 (FedProx) · Karimireddy et al. 2020 (SCAFFOLD) · Wang et al. 2020 (FedNova) · Reddi et al. 2021 (Adaptive Federated Optimization) · Li et al. 2020 (convergence of FedAvg on non-IID data) · Hsu et al. 2019 (Dirichlet partitions) · Blanchard et al. 2017 (Krum) · Kairouz et al. 2021 (Advances and Open Problems in FL). Full list in the technical document.

## License
MIT — see [`LICENSE`](LICENSE).
