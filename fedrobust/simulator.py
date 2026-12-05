"""Federated learning simulator: clients, server, dropout, stragglers, comms, Byzantine attacks."""
import json, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
from .data import build_clients
from .models import MLP
from .algorithms import Server, Update
from .compression import compress
from .metrics import classification_metrics

try:
    import resource
    def _mem(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
except ImportError:
    def _mem(): return float("nan")

class History:
    def __init__(self, algo, cfg): self.algo, self.cfg, self.rounds, self.clients, self.dist = algo, cfg, [], [], []
    def rdf(self): return pd.DataFrame(self.rounds)
    def cdf(self): return pd.DataFrame(self.clients)
    def final_client_acc(self):
        c = self.cdf(); return c[c["round"] == c["round"].max()]["val_acc"].to_numpy() if len(c) else np.array([])
    def save(self, path): json.dump(dict(algo=self.algo, cfg=self.cfg, rounds=self.rounds, clients=self.clients, dist=self.dist),
                                    open(path, "w"), default=lambda o: None if o != o else float(o))
    @classmethod
    def load(cls, path):
        d = json.load(open(path)); h = cls(d["algo"], d["cfg"]); h.rounds, h.clients, h.dist = d["rounds"], d["clients"], d["dist"]; return h

class Simulator:
    def __init__(self, cfg, algo=None):
        self.cfg, self.algo = cfg, algo or cfg["algo"]["name"]; s = cfg["seed"]; sy = cfg["system"]
        torch.manual_seed(s)
        self.clients, self.test = build_clients(cfg, np.random.RandomState(s))  # identical data for every algorithm
        N = self.N = len(self.clients); d = cfg["data"]
        self.model = MLP(d["dim"], cfg["model"]["hidden"], d["n_classes"])
        self.w = p2v(self.model.parameters()).detach().clone()
        r = np.random.RandomState(s + 1)
        self.speed = r.lognormal(0, 0.3, N); slow = r.choice(N, int(sy["straggler_frac"] * N), replace=False); self.speed[slow] *= 0.1
        self.slow, self.byz = set(slow.tolist()), set(r.choice(N, int(sy["byz_frac"] * N), replace=False).tolist())
        self.join = np.zeros(N, int)
        if sy["join_frac"] > 0: self.join[N - int(sy["join_frac"] * N):] = sy["join_round"]
        self.rng = np.random.RandomState(s + 2)
        self.server = Server(self.algo, self.w.numel(), N, cfg)
        self.resid, self.last_loss = [None] * N, np.full(N, np.inf)

    def _local(self, cid, r):
        t, cl = self.cfg["train"], self.clients[cid]; params = list(self.model.parameters())
        w0 = self.w; w = w0.clone(); v2p(w.clone(), params)
        mu = self.cfg["algo"]["mu"] if self.algo == "fedprox" else 0.0
        corr = self.server.c - self.server.ci[cid] if self.algo == "scaffold" else None
        g = torch.Generator().manual_seed(self.cfg["seed"] * 100003 + r * 1009 + cid)
        n, steps, tot = len(cl["y"]), 0, 0.0
        for _ in range(t["epochs"]):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, t["batch_size"]):
                b = perm[i:i + t["batch_size"]]
                for p in params: p.grad = None
                loss = F.cross_entropy(self.model(cl["x"][b]), cl["y"][b]); loss.backward()
                grad = torch.cat([p.grad.reshape(-1) for p in params])
                if mu: grad = grad + mu * (w - w0)
                if corr is not None: grad = grad + corr
                w = w - t["lr"] * grad; v2p(w.clone(), params); steps += 1; tot += loss.item()
        delta = (w - w0).detach(); dc = None
        if corr is not None: dc = -self.server.c + (w0 - w).detach() / (steps * t["lr"])
        sy = self.cfg["system"]
        if cid in self.byz:
            delta = -sy["byz_scale"] * delta if sy["byz_attack"] == "signflip" else torch.randn_like(delta) * (delta.std() + 1e-6) * sy["byz_scale"] * 3
        return Update(cid, delta, n, steps, tot / steps, dc)

    def _select(self, avail, k):
        if self.cfg["train"]["selection"] == "loss" and len(avail) > k:
            cand = self.rng.choice(avail, min(len(avail), 2 * k), replace=False)
            return sorted(cand, key=lambda i: -self.last_loss[i])[:k]
        return self.rng.choice(avail, k, replace=False).tolist()

    @torch.no_grad()
    def _evaluate(self):
        v2p(self.w.clone(), self.model.parameters()); X, y = self.test
        lg = self.model(X); m = classification_metrics(y.numpy(), lg.argmax(1).numpy(), self.cfg["data"]["n_classes"])
        m["loss"] = F.cross_entropy(lg, y).item()
        accs = [(self.model(c["xv"]).argmax(1) == c["yv"]).float().mean().item() for c in self.clients]
        return m, accs

    def run(self, callback=None):
        c, t, sy, cm = self.cfg, self.cfg["train"], self.cfg["system"], self.cfg["comms"]; N, d = self.N, self.w.numel()
        h = History(self.algo, c); h.dist = [cl["counts"].tolist() for cl in self.clients]
        cum, sim, t0 = 0, 0.0, time.time()
        for r in range(1, t["rounds"] + 1):
            avail = [i for i in range(N) if r >= max(1, self.join[i])]
            sel = self._select(avail, max(1, int(round(t["frac"] * len(avail)))))
            status, ups, times, up = {}, [], [], 0
            for cid in sel:
                if self.rng.rand() < sy["dropout"]:
                    status[cid] = "dropped"; self.server.observe(cid, False); continue
                u = self._local(cid, r)
                sp, res, nb = compress(u.delta, cm["topk"], cm["bits"], self.resid[cid] if cm["error_feedback"] else None)
                ok, ct = False, 0.0
                for _ in range(cm["retries"] + 1):  # failure recovery by retransmission
                    up += nb; ct += cm["latency_ms"] / 1e3 + nb * 8 / (cm["bandwidth_mbps"] * 1e6)
                    if self.rng.rand() >= cm["fail_prob"]: ok = True; break
                tt = u.steps * 0.004 / self.speed[cid] + ct
                if not ok: status[cid] = "failed"
                elif cm["deadline_s"] and tt > cm["deadline_s"]: status[cid] = "late"
                else:
                    status[cid] = "ok"; u.delta = sp; u.nbytes = nb; ups.append(u); times.append(tt)
                    if cm["error_feedback"]: self.resid[cid] = res
                    self.last_loss[cid] = u.loss
                self.server.observe(cid, status[cid] == "ok")
            wts, sims = {}, {}
            if ups:
                self.w, p, agg = self.server.aggregate(self.w, ups)
                for u, pi in zip(ups, p.tolist()):
                    wts[u.cid] = pi; sims[u.cid] = F.cosine_similarity(u.delta, agg, dim=0).item()
            down = len(sel) * 4 * d; cum += up + down
            sim += max(times) if times else (cm["deadline_s"] or 0.0)
            m, accs = self._evaluate(); a = np.array(accs)
            h.rounds.append(dict(round=r, acc=m["acc"], macro_f1=m["macro_f1"], bal_acc=m["bal_acc"], loss=m["loss"],
                                 worst_acc=a.min(), mean_client_acc=a.mean(), client_std=a.std(),
                                 bytes_up=up, bytes_down=down, cum_mb=cum / 1e6, sim_time=sim, wall_time=time.time() - t0,
                                 participants=len(ups), dropped=len(sel) - len(ups), mem_mb=_mem()))
            by = {u.cid: u for u in ups}
            for cid in range(N):
                st = "notjoined" if r < max(1, self.join[cid]) else status.get(cid, "idle")
                h.clients.append(dict(round=r, client=cid, status=st, n=len(self.clients[cid]["y"]), val_acc=accs[cid],
                                      train_loss=by[cid].loss if cid in by else None, weight=wts.get(cid),
                                      grad_sim=sims.get(cid), malicious=cid in self.byz, straggler=cid in self.slow))
            if callback: callback(h)
        return h
