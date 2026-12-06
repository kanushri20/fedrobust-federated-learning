# FedRobust

Research-grade federated learning simulator, benchmark and dashboard. All aggregation algorithms are implemented from scratch in PyTorch.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                            # run tests
streamlit run app.py                                 # live dashboard
python run_experiment.py --algos fedavg fedprox fedhaa --seeds 3 --set train.rounds=40 data.alpha=0.1
```

## Documentation
`docs/FedRobust_Technical.pdf` (maths, algorithms, protocol), `docs/FedRobust_Teaching_Guide.pdf` (basics to advanced course with labs and quiz), `docs/FedRobust_Presentation.pptx`. Rebuild PDFs with `make docs`.

## Layout
| Path | Purpose |
|---|---|
| `fedrobust/data.py` | Synthetic data; Dirichlet label skew, quantity, feature, concept, mixed, noisy labels |
| `fedrobust/algorithms.py` | FedAvg, FedProx, SCAFFOLD, FedNova, FedAdam, **FedHAA** (proposed) |
| `fedrobust/simulator.py` | Rounds, selection, dropout, stragglers, late joiners, retries, Byzantine clients |
| `fedrobust/compression.py` | Top-k sparsification, quantization, error feedback, byte accounting |
| `fedrobust/metrics.py` | Accuracy, macro-F1, balanced acc., worst-client, fairness, paired t-test |
| `fedrobust/benchmark.py`, `run_experiment.py` | Multi-seed benchmark, CSV/JSON output, optional MLflow (`--mlflow`) |
| `app.py`, `fedrobust/viz.py` | Dashboard: Overview, Clients, Algorithm comparison, Fairness & robustness, Report |
| `configs/default.yaml` | Every tunable parameter |

## FedHAA (research hypothesis, unvalidated)
Client weight = `n_i^s · exp(−β·div_i/median(div)) · (1+loss_i/mean loss)^γ · reliability_i`, where `div_i` is cosine distance to a robust consensus update, then capped at `cap` so no client dominates. Whether it beats baselines must be established with multi-seed experiments (`--seeds 5`, see p-value column).

## Notes
- Uses a synthetic Gaussian-mixture task so it runs offline in seconds. To use real data, replace `make_dataset` in `data.py`.
- Flower is not required; the simulator is single-process by design so algorithm details stay explicit.
