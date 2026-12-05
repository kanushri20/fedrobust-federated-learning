import copy, pathlib, yaml
DEFAULT = pathlib.Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): _merge(a[k], v)
        else: a[k] = v
    return a

def load_config(path=None, overrides=None):
    """Load default config, merge a YAML file, then dotted overrides ({'train.rounds': 10})."""
    cfg = yaml.safe_load(open(DEFAULT))
    if path: _merge(cfg, yaml.safe_load(open(path)) or {})
    for key, val in (overrides or {}).items():
        d = cfg; parts = key.split(".")
        for p in parts[:-1]: d = d[p]
        if parts[-1] not in d: raise KeyError(f"Unknown config key: {key}")
        d[parts[-1]] = val
    return copy.deepcopy(cfg)
