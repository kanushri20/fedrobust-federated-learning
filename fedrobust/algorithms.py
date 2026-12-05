"""Server-side logic for FedAvg, FedProx, SCAFFOLD, FedNova, FedAdam and the proposed FedHAA
(Heterogeneity-Aware Adaptive aggregation). Client-side corrections live in simulator._local."""
from dataclasses import dataclass
import numpy as np, torch, torch.nn.functional as F

ALGOS = ["fedavg", "fedprox", "scaffold", "fednova", "fedadam", "fedhaa"]
LABELS = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD",
          "fednova": "FedNova", "fedadam": "FedAdam", "fedhaa": "FedHAA (proposed)"}
DEFAULT_SLR = {"fedadam": 0.03}

@dataclass
class Update:
    cid: int; delta: torch.Tensor; n: int; steps: int; loss: float
    dc: torch.Tensor = None; nbytes: int = 0

class Server:
    def __init__(self, algo, dim, N, cfg):
        assert algo in ALGOS, f"unknown algorithm {algo}"
        self.algo, self.a, self.N = algo, cfg["algo"], N
        self.slr = self.a["server_lr"] or DEFAULT_SLR.get(algo, 1.0)
        self.m, self.v, self.c = torch.zeros(dim), torch.zeros(dim), torch.zeros(dim)
        self.ci = [torch.zeros(dim) for _ in range(N)] if algo == "scaffold" else None
        self.rel = np.ones(N)  # EMA of upload success per client

    def observe(self, cid, ok): self.rel[cid] = 0.8 * self.rel[cid] + 0.2 * float(ok)

    def fedhaa_weights(self, ups, D, n):
        """w_i ∝ n_i^s · exp(-β·div_i/median(div)) · (1+loss_i/mean loss)^γ · reliability_i, then capped."""
        a = self.a; p = n / n.sum()
        loss = torch.tensor([u.loss for u in ups], dtype=torch.float32)
        boost = (1 + loss / loss.mean().clamp_min(1e-6)) ** a["gamma"]
        rel = torch.tensor([self.rel[u.cid] for u in ups], dtype=torch.float32).clamp_min(0.05)
        for _ in range(2):  # 2nd pass re-centres on the robust (down-weighted) mean
            ref = p @ D
            div = 1 - F.cosine_similarity(D, ref[None], dim=1).clamp(-1, 1)
            s = n ** a["size_power"] * torch.exp(-a["beta"] * div / div.median().clamp_min(1e-2)) * boost * rel
            p = s / s.sum()
        cap = max(a["cap"], 1.0 / len(ups) + 1e-6)
        for _ in range(10): p = p.clamp(max=cap); p = p / p.sum()
        return p

    def aggregate(self, w, ups):
        D = torch.stack([u.delta for u in ups]); n = torch.tensor([u.n for u in ups], dtype=torch.float32)
        p = self.fedhaa_weights(ups, D, n) if self.algo == "fedhaa" else n / n.sum()
        if self.algo == "scaffold":
            p = torch.full((len(ups),), 1.0 / len(ups)); step = p @ D
            self.c += len(ups) / self.N * torch.stack([u.dc for u in ups]).mean(0)
            for u in ups: self.ci[u.cid] += u.dc
        elif self.algo == "fednova":
            tau = torch.tensor([u.steps for u in ups], dtype=torch.float32)
            step = (p * tau).sum() * (p @ (D / tau[:, None]))
        elif self.algo == "fedadam":
            g = p @ D
            self.m = self.a["beta1"] * self.m + (1 - self.a["beta1"]) * g
            self.v = self.a["beta2"] * self.v + (1 - self.a["beta2"]) * g * g
            step = self.m / (self.v.sqrt() + self.a["tau"])
        else:
            step = p @ D
        return w + self.slr * step, p, p @ D
