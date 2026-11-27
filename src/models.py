import re

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from . import config as C


class Random:
    name = "Случайные"

    def fit(self, data):
        self.r = np.random.default_rng(C.SEED).random((data.n_users, data.n_items), dtype=np.float32)
        return self

    def scores(self, users):
        return self.r[users]


class Popular:
    name = "Популярные"

    def fit(self, data):
        self.pop = data.item_pop.astype(np.float32)
        return self

    def scores(self, users):
        return np.tile(self.pop, (len(users), 1))


class ContentBased:
    # Профиль пользователя — среднее признаков понравившихся фильмов; рекомендации — ближайшие по косинусу фильмы
    name = "Content-Based"

    def __init__(self, w_decade=0.5, w_title=0.5):
        self.w_decade, self.w_title = w_decade, w_title

    def fit(self, data):
        titles = [re.sub(r"\s*\(\d{4}\)\s*$", "", t) for t in data.titles]
        tfidf = TfidfVectorizer(min_df=2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b").fit_transform(titles)
        decade = sp.csr_matrix(np.eye(data.item_decade.max() + 1, dtype=np.float32)[data.item_decade])
        F = sp.hstack([normalize(sp.csr_matrix(data.item_genres)), self.w_decade * decade, self.w_title * tfidf])
        self.F = normalize(sp.csr_matrix(F, dtype=np.float32))
        self.profiles = normalize(data.X @ self.F)
        return self

    def scores(self, users):
        return (self.profiles[users] @ self.F.T).toarray()


class ItemKNN:
    # Item-based Collaborative Filtering: косинусная близость фильмов по пользователям, k ближайших соседей
    name = "ItemKNN"

    def __init__(self, k=100):
        self.k = k

    def fit(self, data):
        Xn = normalize(data.X, axis=0)
        S = (Xn.T @ Xn).toarray().astype(np.float32)
        np.fill_diagonal(S, 0)
        if self.k < S.shape[0]:
            weak = np.argpartition(-S, self.k, axis=0)[self.k:]
            np.put_along_axis(S, weak, 0, axis=0)
        self.S, self.X = S, data.X
        return self

    def scores(self, users):
        return np.asarray(self.X[users] @ self.S)


class PureSVD:
    # Matrix Factorization: усечённое SVD матрицы взаимодействий X ≈ U Σ Vᵀ, оценки = x_u V Vᵀ
    name = "SVD"

    def __init__(self, factors=64):
        self.factors = factors

    def fit(self, data):
        _, _, vt = svds(data.X.astype(np.float64), k=self.factors, random_state=C.SEED)
        self.V, self.X = vt.T.astype(np.float32), data.X
        return self

    def scores(self, users):
        return np.asarray(self.X[users] @ self.V) @ self.V.T


class ALS:
    # Matrix Factorization для неявной обратной связи (Hu, Koren, Volinsky 2008), библиотека implicit
    name = "ALS"

    def __init__(self, factors=64, regularization=0.05, alpha=10.0, iterations=15):
        self.params = dict(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations)

    def fit(self, data):
        from implicit.als import AlternatingLeastSquares
        m = AlternatingLeastSquares(**self.params, random_state=C.SEED, use_gpu=False)
        m.fit(data.X.astype(np.float32), show_progress=False)
        self.U, self.V = np.asarray(m.user_factors), np.asarray(m.item_factors)
        return self

    def scores(self, users):
        return self.U[users] @ self.V.T
