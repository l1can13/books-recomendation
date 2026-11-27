import hashlib
import re
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C

def download_dataset():
    required = ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv", "to_read.csv"]
    if all((C.DATA_ROOT / name).is_file() for name in required):
        return
    C.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    archive = C.DATA_ROOT / "goodbooks-10k.zip"
    urllib.request.urlretrieve(C.DATA_URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != C.DATA_SHA256:
        raise ValueError("Контрольная сумма архива не совпала")
    with zipfile.ZipFile(archive) as bundle:
        for name in required:
            bundle.extract(name, C.DATA_ROOT)


def load_raw():
    ratings = pd.read_csv(C.RAW_DIR / "ratings.csv").rename(columns={"user_id":"user", "book_id":"item"})
    books = pd.read_csv(C.RAW_DIR / "books.csv").rename(columns={"book_id":"item"}).sort_values("item")
    assert ratings.notna().all().all() and ratings.rating.between(1,5).all()
    assert not ratings.duplicated(["user","item"]).any()
    assert books.item.is_unique and ratings.item.isin(books.item).all()
    ratings["ts"] = np.arange(len(ratings))
    return ratings, books


def temporal_split(ratings, q):
    # Глобальное разбиение по времени: всё до момента cut — обучение, после — проверка
    cut = ratings.ts.quantile(q)
    return ratings[ratings.ts <= cut].copy(), ratings[ratings.ts > cut].copy(), cut


# ---------- данные для моделей ----------

@dataclass
class RecData:
    n_users: int
    n_items: int
    X: sp.csr_matrix              # положительные взаимодействия обучения (оценка ≥ 4), 1/0
    seen: sp.csr_matrix           # все оценки обучения — исключаются из рекомендаций
    item_pop: np.ndarray          # число положительных взаимодействий книги в обучении
    relevant: dict                # пользователь → множество книг, понравившихся в периоде проверки
    warm: np.ndarray              # пользователи проверки с историей (≥ 1 положительное в обучении)
    cold: np.ndarray              # пользователи проверки без единой оценки в обучении
    user_feat: dict               # пол, возраст, профессия, регион (первая цифра индекса)
    item_genres: np.ndarray       # n_items × 18, мультиметка жанров
    item_decade: np.ndarray       # номер десятилетия выхода
    titles: list
    genre_names: list
    history: dict = field(default_factory=dict)   # пользователь → фильмы обучения с оценкой ≥ 4 по времени


def build(train, test, users, books):
    uid = {u: i for i, u in enumerate(sorted(users.user))}
    iid = {m: i for i, m in enumerate(sorted(books.item))}
    n_u, n_i = len(uid), len(iid)
    tr = train.assign(u=train.user.map(uid), i=train.item.map(iid))
    te = test.assign(u=test.user.map(uid), i=test.item.map(iid))
    pos = tr[tr.rating >= C.POS_RATING]
    X = sp.csr_matrix((np.ones(len(pos), np.float32), (pos.u, pos.i)), shape=(n_u, n_i))
    seen = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.u, tr.i)), shape=(n_u, n_i))
    te_pos = te[te.rating >= C.POS_RATING]
    relevant = te_pos.groupby("u").i.apply(set).to_dict()
    has_pos = np.asarray(X.sum(1)).ravel() > 0
    has_any = np.asarray(seen.sum(1)).ravel() > 0
    eval_users = np.array(sorted(relevant))
    warm = eval_users[has_pos[eval_users]]
    cold = eval_users[~has_any[eval_users]]

    mv = books.set_index("item").loc[sorted(iid)]
    lang = mv.language_code.fillna("unknown")
    languages = [*lang.value_counts().head(17).index, "other"]
    genres = np.eye(18, dtype=np.float32)[lang.map({g:i for i,g in enumerate(languages)}).fillna(17).astype(int)]
    years = mv.original_publication_year.fillna(0).astype(int) // 10
    decade_idx = np.unique(years, return_inverse=True)[1]
    history = pos.sort_values("ts").groupby("u").i.apply(list).to_dict()
    return RecData(n_u, n_i, X, seen, np.asarray(X.sum(0)).ravel(), relevant, warm, cold, {}, genres,
                   decade_idx, [f"{t} — {a}" for t, a in zip(mv.title, mv.authors)], languages, history)


def describe(data):
    return pd.Series({
        "пользователей с историей в проверке": len(data.warm),
        "новых пользователей в проверке": len(data.cold),
        "положительных взаимодействий в обучении": int(data.X.nnz),
        "книг с положительными оценками в обучении": int((data.item_pop > 0).sum()),
        "книг в каталоге": data.n_items,
    })
