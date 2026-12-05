"""CLI: python run_experiment.py --algos fedavg fedhaa --seeds 3 --set data.alpha=0.1 train.rounds=40"""
import argparse, ast, pathlib
from fedrobust import load_config, ALGOS
from fedrobust.benchmark import run_benchmark, summary_table

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.rounds=10")
    ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try: ov[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError): ov[k] = v
    cfg = load_config(a.config, ov); out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    seeds = [cfg["seed"] + i for i in range(a.seeds)]
    res = run_benchmark(cfg, a.algos, seeds, callback=lambda al, s, h: print(f"\r{al} seed={s} round {len(h.rounds)}/{cfg['train']['rounds']} acc={h.rounds[-1]['acc']:.3f}", end=""))
    print()
    for al, hs in res.items():
        for s, h in zip(seeds, hs): h.save(out / f"{al}_seed{s}.json")
    tbl = summary_table(res); print(tbl.to_string(index=False)); tbl.to_csv(out / "summary.csv", index=False)
    if a.mlflow:
        import mlflow
        for al, hs in res.items():
            for s, h in zip(seeds, hs):
                with mlflow.start_run(run_name=f"{al}-{s}"):
                    mlflow.log_params({"algo": al, "seed": s, "alpha": cfg["data"]["alpha"], "partition": cfg["data"]["partition"]})
                    for rec in h.rounds: mlflow.log_metrics({k: v for k, v in rec.items() if k != "round" and v == v}, step=rec["round"])

if __name__ == "__main__": main()
