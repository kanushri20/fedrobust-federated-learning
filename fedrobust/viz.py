"""Plotly figures shared by the dashboard and the HTML report."""
import numpy as np, plotly.graph_objects as go
from plotly.subplots import make_subplots
from .algorithms import LABELS
PAL = ["#2f6fed", "#e5534b", "#2faa7e", "#f0a23b", "#8b6fd6", "#5b6b7f"]
STATUS = {"notjoined": 0, "idle": 1, "ok": 2, "dropped": 3, "failed": 3, "late": 3}

def _fig(fig, h=340, title=None):
    fig.update_layout(template="plotly_white", height=h, title=title, margin=dict(l=10, r=10, t=44 if title else 14, b=10),
                      legend=dict(orientation="h", y=1.15), font=dict(family="Inter, Segoe UI, sans-serif"))
    return fig

def curve(runs, y="acc", x="round", title=None, h=340):
    fig = go.Figure()
    for i, (n, hh) in enumerate(runs.items()):
        df = hh.rdf(); fig.add_scatter(x=df[x], y=df[y], name=LABELS.get(n, n), mode="lines", line=dict(color=PAL[i % 6], width=2.5))
    fig.update_xaxes(title=dict(round="Communication round", cum_mb="Cumulative traffic (MB)", sim_time="Simulated time (s)").get(x, x))
    return _fig(fig, h, title)

def participation(hh):
    c = hh.cdf(); z = c.assign(s=c["status"].map(STATUS)).pivot(index="client", columns="round", values="s")
    cs = [[0, "#ffffff"], [.25, "#ffffff"], [.25, "#e9edf3"], [.5, "#e9edf3"], [.5, "#7bc4a4"], [.75, "#7bc4a4"], [.75, "#e5534b"], [1, "#e5534b"]]
    fig = go.Figure(go.Heatmap(z=z.values, x=z.columns, y=[f"client_{i}" for i in z.index], colorscale=cs, zmin=0, zmax=3, showscale=False, xgap=2, ygap=2,
                               hovertemplate="round %{x}<br>%{y}<extra></extra>"))
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(title="Round (green = contributed, red = dropped/failed/late, grey = idle)")
    return _fig(fig, max(260, 18 * len(z)))

def distribution(hh):
    D = np.array(hh.dist); fig = go.Figure()
    for k in range(D.shape[1]): fig.add_bar(x=[f"c{i}" for i in range(len(D))], y=D[:, k], name=f"class {k}")
    fig.update_layout(barmode="stack"); fig.update_yaxes(title="Training samples")
    return _fig(fig, 340, "Client data distribution")

def spread(hh, col="val_acc", title="Per-client accuracy by round"):
    c = hh.cdf(); fig = go.Figure()
    fig.add_box(x=c["round"], y=c[col], marker_color=PAL[0], line_width=1, boxpoints=False)
    fig.update_xaxes(title="Round"); return _fig(fig, 300, title)

def pairwise(hh, r):
    c = hh.cdf(); c = c[(c["round"] == r) & (c["status"] == "ok")].sort_values("grad_sim", ascending=False)
    if c.empty: return None
    cols = [("train_loss", "Loss", "#e5534b"), ("val_acc", "Accuracy", "#2f6fed"), ("n", "Samples", "#2faa7e"), ("weight", "Agg. weight", "#8b6fd6"), ("grad_sim", "Gradient sim.", "#f0a23b")]
    fig = make_subplots(rows=1, cols=5, shared_yaxes=True, subplot_titles=[x[1] for x in cols], horizontal_spacing=0.015)
    y = [f"client_{i}" for i in c["client"]]
    for j, (k, _, col) in enumerate(cols, 1): fig.add_bar(x=c[k], y=y, orientation="h", marker_color=col, row=1, col=j, showlegend=False)
    fig.update_yaxes(autorange="reversed"); return _fig(fig, max(260, 24 * len(c) + 80))

def final_clients(hh):
    c = hh.cdf(); c = c[c["round"] == c["round"].max()].sort_values("val_acc")
    colors = [PAL[1] if m else (PAL[3] if i == 0 else PAL[0]) for i, m in enumerate(c["malicious"])]
    fig = go.Figure(go.Bar(x=[f"client_{i}" for i in c["client"]], y=c["val_acc"], marker_color=colors))
    fig.add_hline(y=c["val_acc"].mean(), line_dash="dot", annotation_text="mean"); fig.update_yaxes(title="Validation accuracy", range=[0, 1])
    return _fig(fig, 320, "Final accuracy per client (worst = orange, malicious = red)")
