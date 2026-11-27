import numpy as np
import pandas as pd

from . import config as C


def top_k(scores, exclude, k=C.K):
    # scores: пользователи × фильмы; exclude: разреженная матрица уже оценённых фильмов этих пользователей
    s = np.array(scores, dtype=np.float32, copy=True)
    rows, cols = exclude.nonzero()
    s[rows, cols] = -np.inf
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)


def recommend(model, data, users, k=C.K, batch=1024):
    out = []
    for b in range(0, len(users), batch):
        u = users[b:b + batch]
        out.append(top_k(model.scores(u), data.seen[u], k))
    return np.vstack(out)


def per_user(recs, users, data, k=C.K):
    disc = 1 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, rec in zip(users, recs):
        rel = data.relevant[u]
        hits = np.array([i in rel for i in rec[:k]], dtype=float)
        n_rel = min(len(rel), k)
        first = np.flatnonzero(hits)
        rows.append({
            "Precision": hits.mean(),
            "Recall": hits.sum() / len(rel),
            "nDCG": (hits * disc).sum() / disc[:n_rel].sum(),
            "MAP": (np.cumsum(hits) / np.arange(1, k + 1) * hits).sum() / n_rel,
            "MRR": 1 / (first[0] + 1) if len(first) else 0.0,
            "HitRate": float(hits.any()),
        })
    return pd.DataFrame(rows, index=users)


def beyond_accuracy(recs, data, k=C.K):
    # Coverage — доля каталога, попавшая в рекомендации; Novelty — средняя «неожиданность» −log2 популярности;
    # Diversity — среднее попарное различие жанров внутри списка (1 − коэффициент Жаккара)
    n_hist = int((np.asarray(data.X.sum(1)).ravel() > 0).sum())
    p = (data.item_pop + 1) / (n_hist + 1)
    g = data.item_genres.astype(bool)
    div = []
    for rec in recs[:, :k]:
        gg = g[rec]
        inter = gg.astype(int) @ gg.T.astype(int)
        size = gg.sum(1)
        union = size[:, None] + size[None, :] - inter
        jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        iu = np.triu_indices(len(rec), 1)
        div.append(1 - jac[iu].mean())
    return {"Coverage": len(np.unique(recs[:, :k])) / data.n_items,
            "Novelty": float(-np.log2(p[recs[:, :k]]).mean()),
            "Diversity": float(np.mean(div))}


def evaluate(recs, users, data, k=C.K):
    pu = per_user(recs, users, data, k)
    return pd.Series({**pu.mean().to_dict(), **beyond_accuracy(recs, data, k)}), pu


def bootstrap_diff(a, b, n=10000, seed=C.SEED):
    # Парный бутстрэп по пользователям: средняя разница a − b и 95 %-ный доверительный интервал
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return d.mean(), lo, hi
