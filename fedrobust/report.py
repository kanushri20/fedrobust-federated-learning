import html, plotly.io as pio
from .viz import curve
from .benchmark import summary_table

def build_html(runs, cfg):
    tbl = summary_table({k: [v] for k, v in runs.items()}).to_html(index=False, border=0)
    figs = "".join(pio.to_html(curve(runs, y, x, t), full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                   for i, (y, x, t) in enumerate([("acc", "round", "Global accuracy"), ("loss", "round", "Global loss"),
                                                  ("worst_acc", "round", "Worst-client accuracy"), ("acc", "cum_mb", "Accuracy vs communication")]))
    import yaml
    return f"<html><head><meta charset='utf-8'><title>FedRobust report</title><style>body{{font-family:Segoe UI,sans-serif;max-width:1000px;margin:2rem auto}}td,th{{padding:4px 10px;text-align:left}}</style></head><body><h1>FedRobust experiment report</h1>{tbl}{figs}<h2>Configuration</h2><pre>{html.escape(yaml.safe_dump(cfg))}</pre></body></html>"
