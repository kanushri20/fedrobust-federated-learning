import numpy as np, pandas as pd
from .simulator import Simulator
from .algorithms import ALGOS, LABELS
from .metrics import fairness, rounds_to_target, paired_test

def run_benchmark(cfg, algos=ALGOS, seeds=(42,), callback=None):
    """Return {algo: [History per seed]}. Same seed => identical data/system for every algorithm."""
    out = {}
    for a in algos:
        out[a] = []
        for s in seeds:
            c = {**cfg, "seed": int(s)}
            out[a].append(Simulator(c, a).run(callback=(lambda h, a=a, s=s: callback(a, s, h)) if callback else None))
    return out

def summary_table(res, target=0.7):
    rows, base = [], None
    for a, hs in res.items():
        fin = [h.rdf().iloc[-1] for h in hs]; accs = np.array([f["acc"] for f in fin])
        if base is None: base = accs
        fa = [fairness(h.final_client_acc()) for h in hs]; rt = [rounds_to_target(h.rdf(), target) for h in hs]
        rt = [x for x in rt if x is not None]; p = paired_test(base, accs) if a != list(res)[0] else None
        rows.append({"Algorithm": LABELS.get(a, a), "Accuracy": f"{accs.mean():.3f} ± {accs.std():.3f}",
                     "Macro-F1": f"{np.mean([f['macro_f1'] for f in fin]):.3f}", "Balanced acc": f"{np.mean([f['bal_acc'] for f in fin]):.3f}",
                     "Worst-client acc": f"{np.mean([x['worst'] for x in fa]):.3f}", f"Rounds to {target:.0%}": f"{np.mean(rt):.1f}" if rt else "–",
                     "Comm (MB)": f"{np.mean([f['cum_mb'] for f in fin]):.1f}", "Time (s)": f"{np.mean([f['wall_time'] for f in fin]):.1f}",
                     "Peak mem (MB)": f"{np.nanmax([f['mem_mb'] for f in fin]):.0f}", "p-value vs first": "–" if p is None else f"{p:.3f}"})
    return pd.DataFrame(rows)
