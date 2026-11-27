import itertools
import time

import numpy as np
import pandas as pd

from . import config as C
from .metrics import evaluate, per_user, recommend


def run(model, data, users, k=C.K, fit=True):
    # Обучение на data.X (если fit) и оценка на пользователях users; возвращает метрики, метрики по пользователям, списки
    t0 = time.time()
    if fit:
        model.fit(data)
    fit_sec = time.time() - t0 if fit else getattr(model, "train_sec", float("nan"))
    recs = recommend(model, data, users, k)
    summary, pu = evaluate(recs, users, data, k)
    summary["обучение, с"] = fit_sec
    return summary, pu, recs


def grid(params):
    keys = list(params)
    return [dict(zip(keys, v)) for v in itertools.product(*params.values())]


def tune(make, params, inner, k=C.K):
    # Перебор гиперпараметров по сетке, оценка nDCG@k на валидационных пользователях
    rows = []
    for p in grid(params):
        t0 = time.time()
        m = make(**p).fit(inner)
        recs = recommend(m, inner, inner.warm, k)
        pu = per_user(recs, inner.warm, inner, k)
        rows.append({**p, "val_nDCG": pu.nDCG.mean(), "val_Recall": pu.Recall.mean(), "сек": time.time() - t0})
    return pd.DataFrame(rows).sort_values("val_nDCG", ascending=False).reset_index(drop=True)


def tune_torch(make, params, inner):
    # То же для нейросетей: каждое сочетание обучается с ранней остановкой по nDCG@10 на валидации
    rows, histories = [], {}
    for p in grid(params):
        m = make(**p).fit(inner, validate=True)
        rows.append({**p, "val_nDCG": max(h.get("val_nDCG", -1) for h in m.history), "эпоха": m.best_epoch,
                     "сек": m.train_sec})
        histories[tuple(p.values())] = pd.DataFrame(m.history)
    return pd.DataFrame(rows).sort_values("val_nDCG", ascending=False).reset_index(drop=True), histories


def latency_ms(model, data, users, n=200, k=C.K):
    # Медианное время выдачи рекомендаций одному пользователю (оценки по каталогу + отбор top-k)
    times = []
    for u in users[:n]:
        t0 = time.perf_counter()
        recommend(model, data, np.array([u]), k)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))
