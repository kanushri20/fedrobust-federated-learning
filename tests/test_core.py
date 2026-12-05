import numpy as np, torch, pytest
from fedrobust import load_config, Simulator, ALGOS
from fedrobust.data import partition, build_clients
from fedrobust.compression import compress
from fedrobust.algorithms import Server, Update

def tiny(**o):
    base = {"data.n_samples": 2400, "data.n_clients": 6, "data.dim": 16, "train.rounds": 4, "train.epochs": 1, "model.hidden": 32}
    return load_config(overrides={**base, **o})

@pytest.mark.parametrize("mode", ["iid", "label", "quantity", "feature", "concept", "mixed"])
def test_partition_modes(mode):
    c, _ = build_clients(tiny(**{"data.partition": mode}), np.random.RandomState(0))
    assert len(c) == 6 and all(len(x["y"]) > 5 for x in c)

def test_partition_covers_all_once():
    y = np.random.RandomState(0).randint(0, 10, 3000)
    idx = np.concatenate(partition(y, 10, "label", 0.1, np.random.RandomState(1)))
    assert len(idx) == len(set(idx)) == 3000

def test_compression():
    x = torch.randn(1000)
    sp, res, nb = compress(x, topk=0.1)
    assert (sp != 0).sum() == 100 and torch.allclose(sp + res, x) and nb < 4000
    q, _, nb2 = compress(x, bits=4); assert nb2 < 4000 and torch.unique(q).numel() <= 16

def test_fedhaa_weights_valid_and_robust():
    cfg = tiny(); s = Server("fedhaa", 50, 6, cfg); g = torch.randn(50)
    ups = [Update(i, g + 0.1 * torch.randn(50), 100, 10, 1.0) for i in range(5)] + [Update(5, -3 * g, 100, 10, 1.0)]
    _, p, _ = s.aggregate(torch.zeros(50), ups)
    assert abs(p.sum() - 1) < 1e-5 and p.max() <= cfg["algo"]["cap"] + 1e-5 and p[5] < p[:5].mean()

@pytest.mark.parametrize("algo", ALGOS)
def test_each_algorithm_learns(algo):
    h = Simulator(tiny(**{"train.rounds": 6}), algo).run()
    assert h.rounds[-1]["acc"] > 0.2 and np.isfinite(h.rounds[-1]["loss"])

def test_reproducible():
    a = Simulator(tiny(), "fedavg").run().rounds[-1]["acc"]; b = Simulator(tiny(), "fedavg").run().rounds[-1]["acc"]
    assert a == b

def test_dropout_join_and_comms_stress():
    cfg = tiny(**{"system.dropout": 0.5, "system.join_frac": 0.3, "system.join_round": 3, "system.byz_frac": 0.2,
                  "comms.topk": 0.2, "comms.bits": 8, "comms.fail_prob": 0.3, "train.rounds": 5})
    h = Simulator(cfg, "fedhaa").run(); c = h.cdf()
    assert (c[c["round"] < 3].query("client>=5")["status"] == "notjoined").all() and h.rounds[-1]["cum_mb"] > 0
