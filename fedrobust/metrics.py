import numpy as np
from scipy import stats

def classification_metrics(y, pred, C):
    cm = np.bincount(y * C + pred, minlength=C * C).reshape(C, C).astype(float)
    tp = np.diag(cm); rec = tp / np.maximum(cm.sum(1), 1); prec = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12); present = cm.sum(1) > 0
    return dict(acc=tp.sum() / cm.sum(), macro_f1=f1[present].mean(), bal_acc=rec[present].mean())

def rounds_to_target(df, target, col="acc"):
    hit = df[df[col] >= target]
    return int(hit["round"].iloc[0]) if len(hit) else None

def fairness(accs):
    a = np.asarray(accs, float)
    return dict(worst=a.min(), best=a.max(), mean=a.mean(), std=a.std(), p10=np.percentile(a, 10),
                min_max=a.min() / max(a.max(), 1e-12), gap=a.max() - a.min())

def paired_test(base, other):
    """Paired t-test across seeds (needs >=2 seeds). Returns p-value or None."""
    if len(base) < 2 or np.allclose(base, other): return None
    return float(stats.ttest_rel(other, base).pvalue)
