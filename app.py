"""FedRobust dashboard: streamlit run app.py"""
import glob, os, numpy as np, pandas as pd, streamlit as st
from fedrobust import load_config, Simulator, History, ALGOS, LABELS
from fedrobust.metrics import fairness
from fedrobust import viz
from fedrobust.report import build_html

st.set_page_config(page_title="FedRobust", page_icon="🛡️", layout="wide")
st.markdown("""<style>.badge{background:#e3f4ea;color:#1f7a4d;padding:2px 12px;border-radius:12px;font-size:.8rem;margin-left:10px}
.big{font-size:2.6rem;font-weight:700;color:#2f6fed;line-height:1}.panel{background:#eef4ff;border-radius:14px;padding:18px}
[data-testid=stMetricValue]{font-size:1.6rem}</style>""", unsafe_allow_html=True)
runs = st.session_state.setdefault("runs", {})
base = load_config()

# ---------- sidebar: experiment configuration ----------
sb = st.sidebar; sb.title("🛡️ FedRobust"); sb.caption("Experiment configuration")
algos = sb.multiselect("Algorithms", ALGOS, ["fedavg", "fedprox", "fedhaa"], format_func=LABELS.get, key="algos")
with sb.expander("Data heterogeneity", True):
    part = st.selectbox("Partition", ["iid", "label", "quantity", "feature", "concept", "mixed"], 1, key="part")
    alpha = st.slider("Dirichlet α (low = more skew)", 0.05, 5.0, 0.3, key="alpha")
    ncl = st.slider("Clients", 4, 100, 20, key="ncl")
    noisy = st.slider("Noisy-label clients", 0.0, 1.0, 0.0, 0.05, key="noisy")
with sb.expander("Training", True):
    rounds = st.number_input("Rounds", 2, 300, 30, key="rounds"); frac = st.slider("Participation", 0.05, 1.0, 0.5, key="frac")
    epochs = st.number_input("Local epochs", 1, 10, 2, key="epochs"); lr = st.number_input("Learning rate", 0.001, 1.0, 0.05, format="%.3f", key="lr")
    seed = st.number_input("Seed", 0, 10**6, 42, key="seed")
with sb.expander("Communication"):
    topk = st.slider("Top-k keep ratio", 0.01, 1.0, 1.0, key="topk"); bits = st.select_slider("Quantization bits", [2, 4, 8, 16, 32], 32, key="bits")
    bw = st.number_input("Bandwidth (Mbps)", 0.1, 1000.0, 10.0, key="bw"); fail = st.slider("Upload failure prob.", 0.0, 0.9, 0.0, key="fail")
with sb.expander("Unreliable & adversarial clients"):
    drop = st.slider("Dropout", 0.0, 0.9, 0.0, key="drop"); strag = st.slider("Stragglers", 0.0, 0.8, 0.0, key="strag")
    join = st.slider("Late-joining clients", 0.0, 0.5, 0.0, key="join"); byz = st.slider("Byzantine clients", 0.0, 0.5, 0.0, key="byz")
cfg = load_config(overrides={"seed": int(seed), "data.partition": part, "data.alpha": alpha, "data.n_clients": ncl, "data.noisy_frac": noisy,
    "train.rounds": int(rounds), "train.frac": frac, "train.epochs": int(epochs), "train.lr": lr, "comms.topk": topk, "comms.bits": bits,
    "comms.bandwidth_mbps": bw, "comms.fail_prob": fail, "system.dropout": drop, "system.straggler_frac": strag, "system.join_frac": join, "system.byz_frac": byz})
go = sb.button("▶ Run experiment", type="primary", width="stretch", disabled=not algos)
saved = sorted(glob.glob("results/*_seed*.json"))
if saved and sb.button("Load saved runs", width="stretch"):
    for p in saved: runs[os.path.basename(p).split("_seed")[0] + " (saved)"] = History.load(p)

# ---------- live run ----------
if go:
    runs.clear(); st.session_state["cfg"] = cfg; head = st.empty(); bar = st.progress(0.0); live = st.empty(); total = len(algos) * cfg["train"]["rounds"]; done = 0
    for a in algos:
        def cb(h, a=a):
            runs[a] = h; r = h.rounds[-1]; frac_done = (done + r["round"]) / total
            bar.progress(frac_done); head.info(f"Running **{LABELS[a]}** — round {r['round']}/{cfg['train']['rounds']} · accuracy {r['acc']:.1%}")
            live.plotly_chart(viz.curve(runs, "acc", title="Global accuracy (live)", h=300), width="stretch")
        Simulator(cfg, a).run(callback=cb); done += cfg["train"]["rounds"]
    head.success("Experiment complete."); bar.empty(); live.empty()

if not runs:
    st.title("Federated learning research workbench")
    st.write("Choose algorithms and heterogeneity settings in the sidebar, then **Run experiment**. Results stream in round by round.")
    st.stop()

t_over, t_cl, t_cmp, t_fair, t_rep = st.tabs(["Overview", "Clients", "Algorithm comparison", "Fairness & robustness", "Report"])
names = list(runs)

with t_over:
    sel = st.selectbox("Run", names, format_func=lambda n: LABELS.get(n, n), key="o_run"); h = runs[sel]; df = h.rdf(); last = df.iloc[-1]; R = h.cfg["train"]["rounds"]
    st.markdown(f"## Federated model <span class='badge'>{'Complete' if last['round']==R else 'Active'}</span>", unsafe_allow_html=True)
    st.caption(f"{LABELS.get(sel, sel)} • round {int(last['round'])} / {R} • {last['acc']:.1%} accuracy • {h.cfg['data']['partition']} partition, α={h.cfg['data']['alpha']}")
    c1, c2 = st.columns([1, 2.2])
    with c1:
        st.markdown(f"<div class='panel'>Accuracy<div class='big'>{last['acc']:.1%}</div><br>Macro-F1 <b>{last['macro_f1']:.3f}</b><br>Balanced acc. <b>{last['bal_acc']:.3f}</b><br>"
                    f"Samples <b>{sum(sum(d) for d in h.dist):,}</b><br>Traffic <b>{last['cum_mb']:.1f} MB</b><br>Wall time <b>{last['wall_time']:.1f}s</b></div>", unsafe_allow_html=True)
    c2.plotly_chart(viz.curve({sel: h}, "acc", title="Accuracy per round"), width="stretch")
    st.markdown("**Participation by round**"); st.plotly_chart(viz.participation(h), width="stretch")

with t_cl:
    sel = st.selectbox("Run", names, format_func=lambda n: LABELS.get(n, n), key="c_run"); h = runs[sel]; R = len(h.rounds)
    a, b = st.columns(2); a.plotly_chart(viz.distribution(h), width="stretch"); b.plotly_chart(viz.spread(h), width="stretch")
    r = st.slider("Inspect communication round", 1, R, R, key="c_round"); fig = viz.pairwise(h, r)
    st.markdown("**Pairwise client comparison** (sorted by cosine similarity to the aggregated update)")
    st.plotly_chart(fig, width="stretch") if fig else st.warning("No client contributed in this round.")

with t_cmp:
    m1, m2 = st.columns(2)
    m1.plotly_chart(viz.curve(runs, "acc", title="Global accuracy"), width="stretch"); m2.plotly_chart(viz.curve(runs, "loss", title="Global loss"), width="stretch")
    m3, m4 = st.columns(2)
    m3.plotly_chart(viz.curve(runs, "acc", "cum_mb", "Accuracy vs. communication cost"), width="stretch")
    m4.plotly_chart(viz.curve(runs, "worst_acc", title="Worst-client accuracy"), width="stretch")
    from fedrobust.benchmark import summary_table
    st.dataframe(summary_table({k: [v] for k, v in runs.items()}), hide_index=True, width="stretch")
    st.caption("Multi-seed significance tests: `python run_experiment.py --seeds 5` (paired t-test, p-value column).")

with t_fair:
    sel = st.selectbox("Run", names, format_func=lambda n: LABELS.get(n, n), key="f_run"); h = runs[sel]; f = fairness(h.final_client_acc())
    k = st.columns(5); k[0].metric("Worst-client acc.", f"{f['worst']:.3f}"); k[1].metric("Min:Max ratio", f"{f['min_max']:.3f}"); k[2].metric("Accuracy gap", f"{f['gap']:.3f}")
    k[3].metric("Std across clients", f"{f['std']:.3f}"); k[4].metric("10th percentile", f"{f['p10']:.3f}")
    st.plotly_chart(viz.final_clients(h), width="stretch")
    cdf = h.cdf(); st.markdown("**Robustness**"); r1, r2, r3 = st.columns(3)
    r1.metric("Dropped uploads", int((cdf["status"].isin(["dropped", "failed", "late"])).sum())); r2.metric("Malicious clients", int(cdf[cdf["round"] == 1]["malicious"].sum()))
    ok = cdf[(cdf["status"] == "ok") & cdf["weight"].notna()]; mal = ok[ok["malicious"]]["weight"].mean() if ok["malicious"].any() else 0.0
    r3.metric("Avg. weight on malicious", f"{mal:.3f}" if ok["malicious"].any() else "n/a")

with t_rep:
    st.write("Download the full experiment: metrics, charts and configuration.")
    cfg_used = st.session_state.get("cfg", cfg); only = {k: v for k, v in runs.items() if not k.endswith("(saved)")} or runs
    st.download_button("Download HTML report", build_html(only, cfg_used), "fedrobust_report.html", "text/html")
    st.download_button("Download round metrics (CSV)", pd.concat([v.rdf().assign(algo=k) for k, v in runs.items()]).to_csv(index=False), "rounds.csv", "text/csv")
    st.download_button("Download client log (CSV)", pd.concat([v.cdf().assign(algo=k) for k, v in runs.items()]).to_csv(index=False), "clients.csv", "text/csv")
