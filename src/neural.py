import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import config as C
from .metrics import per_user, recommend

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _seed():
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)


def _bpr_batches(X, batch_size, rng):
    # Тройки (пользователь, понравившийся фильм, случайный фильм) для попарной функции потерь BPR
    u, i = X.nonzero()
    perm = rng.permutation(len(u))
    for b in range(0, len(u), batch_size):
        idx = perm[b:b + batch_size]
        users = u[idx]
        negatives = rng.integers(0, X.shape[1], len(idx))
        occupied = np.asarray(X[users, negatives]).ravel() > 0
        while occupied.any():
            negatives[occupied] = rng.integers(0, X.shape[1], occupied.sum())
            occupied = np.asarray(X[users, negatives]).ravel() > 0
        yield users, i[idx], negatives


class TorchRecommender:
    # Общий цикл: обучение по эпохам, оценка nDCG@10 на валидации каждые eval_every эпох, лучший чекпойнт
    name = "torch"

    def __init__(self, epochs=40, lr=1e-3, weight_decay=0.0, batch_size=4096, eval_every=2, patience=4):
        self.epochs, self.lr, self.weight_decay = epochs, lr, weight_decay
        self.batch_size, self.eval_every, self.patience = batch_size, eval_every, patience

    def _setup(self, data):
        raise NotImplementedError

    def _epoch(self, data, opt, rng):
        raise NotImplementedError

    @torch.no_grad()
    def _embeddings(self):
        raise NotImplementedError

    def fit(self, data, validate=False, epochs=None):
        _seed()
        rng = np.random.default_rng(C.SEED)
        self._setup(data)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.history, best, best_state, bad = [], -1.0, None, 0
        t0 = time.time()
        for ep in range(1, (epochs or self.epochs) + 1):
            self.net.train()
            loss = self._epoch(data, opt, rng)
            row = {"epoch": ep, "loss": loss, "sec": time.time() - t0}
            if validate and ep % self.eval_every == 0:
                self._cache = None
                row["val_nDCG"] = per_user(recommend(self, data, data.warm), data.warm, data).nDCG.mean()
                if row["val_nDCG"] > best:
                    best, best_state, bad, self.best_epoch = row["val_nDCG"], copy.deepcopy(self.net.state_dict()), 0, ep
                else:
                    bad += 1
            print(f"{self.name} {ep}/{epochs or self.epochs}: loss={loss:.4f}, {time.time()-t0:.1f} s", flush=True)
            self.history.append(row)
            if validate and bad >= self.patience:
                break
        if validate:
            self.net.load_state_dict(best_state)
        self.train_sec = time.time() - t0
        self._cache = None
        return self

    def scores(self, users):
        if getattr(self, "_cache", None) is None:
            self.net.eval()
            self._cache = self._embeddings()
        U, V, b = self._cache
        s = U[torch.as_tensor(users, device=DEVICE)] @ V.T + b
        return s.float().cpu().numpy()


# ---------- LightFM-гибрид ----------

class _LightFMNet(nn.Module):
    def __init__(self, n_users, n_items, n_dec, dim):
        super().__init__()
        e = lambda n: nn.Embedding(n, dim)
        self.uid = e(n_users)
        self.iid, self.dec, self.genre = e(n_items), e(n_dec), nn.Parameter(torch.zeros(18, dim))
        self.ibias, self.gbias, self.dbias = nn.Embedding(n_items, 1), nn.Parameter(torch.zeros(18)), nn.Embedding(n_dec, 1)
        for m in [self.uid, self.iid, self.dec]:
            nn.init.normal_(m.weight, std=0.01)
        nn.init.normal_(self.genre, std=0.01)
        nn.init.zeros_(self.ibias.weight)
        nn.init.zeros_(self.dbias.weight)


class LightFMHybrid(TorchRecommender):
    # Представление пользователя и фильма = сумма эмбеддингов его признаков (как в LightFM, Kula 2015).
    # Для пользователей и фильмов без истории id-эмбеддинг не используется — остаются признаки.
    name = "LightFM-гибрид"

    def __init__(self, dim=64, id_dropout=0.3, **kw):
        super().__init__(**kw)
        self.dim, self.id_dropout = dim, id_dropout

    def _setup(self, data):
        t = lambda a, dt=torch.long: torch.as_tensor(np.array(a, copy=True), dtype=dt, device=DEVICE)
        self.genres = t(data.item_genres, torch.float32)
        self.genres_n = self.genres / self.genres.sum(1, keepdim=True).clamp(min=1)
        self.dec = t(data.item_decade)
        self.u_hist = t(np.asarray(data.X.sum(1)).ravel() > 0, torch.bool)
        self.i_hist = t(data.item_pop > 0, torch.bool)
        self.net = _LightFMNet(data.n_users, data.n_items, int(data.item_decade.max()) + 1, self.dim).to(DEVICE)

    def _users(self, u, train=False):
        n = self.net
        keep = self.u_hist[u] & (torch.rand(len(u), device=DEVICE) >= self.id_dropout if train else True)
        return n.uid(u) * keep[:, None]

    def _items(self, i, train=False):
        n = self.net
        keep = self.i_hist[i] & (torch.rand(len(i), device=DEVICE) >= self.id_dropout if train else True)
        v = n.iid(i) * keep[:, None] + self.genres_n[i] @ n.genre + n.dec(self.dec[i])
        b = n.ibias(i).squeeze(-1) * keep + self.genres_n[i] @ n.gbias + n.dbias(self.dec[i]).squeeze(-1)
        return v, b

    def _epoch(self, data, opt, rng):
        total, n = 0.0, 0
        for u, i, j in _bpr_batches(data.X, self.batch_size, rng):
            u, i, j = (torch.as_tensor(x, device=DEVICE) for x in (u, i, j))
            eu = self._users(u, True)
            (vi, bi), (vj, bj) = self._items(i, True), self._items(j, True)
            loss = -F.logsigmoid((eu * vi).sum(1) + bi - (eu * vj).sum(1) - bj).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        return total / n

    @torch.no_grad()
    def _embeddings(self):
        U = self._users(torch.arange(len(self.u_hist), device=DEVICE))
        V, b = self._items(torch.arange(len(self.i_hist), device=DEVICE))
        return U, V, b


# ---------- Two-Tower ----------

class _TwoTowerNet(nn.Module):
    def __init__(self, n_users, n_items, n_dec, dim, hidden):
        super().__init__()
        self.uid, self.hist = nn.Embedding(n_users, dim), nn.Embedding(n_items, dim)
        self.user_mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.iid, self.dec = nn.Embedding(n_items, dim), nn.Embedding(n_dec, dim)
        self.genre = nn.Linear(18, dim, bias=False)
        self.item_mlp = nn.Sequential(nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        for m in [self.uid, self.hist, self.iid, self.dec]:
            nn.init.normal_(m.weight, std=0.05)


class TwoTower(TorchRecommender):
    name = "Two-Tower"

    def __init__(self, dim=64, hidden=256, temperature=0.1, id_dropout=0.3, **kw):
        super().__init__(**kw)
        self.dim, self.hidden, self.temperature, self.id_dropout = dim, hidden, temperature, id_dropout

    def _setup(self, data):
        t = lambda a, dt=torch.long: torch.as_tensor(np.array(a, copy=True), dtype=dt, device=DEVICE)
        self.Xd = t(data.X.toarray(), torch.float32)
        self.genres, self.dec = t(data.item_genres, torch.float32), t(data.item_decade)
        self.u_hist = t(np.asarray(data.X.sum(1)).ravel() > 0, torch.bool)
        self.i_hist = t(data.item_pop > 0, torch.bool)
        self.net = _TwoTowerNet(data.n_users, data.n_items, int(data.item_decade.max()) + 1, self.dim, self.hidden).to(DEVICE)

    def _users(self, u, target=None, train=False):
        n = self.net
        rows = self.Xd[u]
        s, cnt = rows @ n.hist.weight, rows.sum(1)
        if target is not None:   # целевой фильм не должен входить в историю
            s, cnt = s - n.hist(target), cnt - 1
        mean = s / cnt.clamp(min=1)[:, None]
        keep = self.u_hist[u] & (torch.rand(len(u), device=DEVICE) >= self.id_dropout if train else True)
        return F.normalize(n.user_mlp(torch.cat([n.uid(u) * keep[:, None], mean], 1)), dim=1)

    def _items(self, train=False):
        n = self.net
        all_i = torch.arange(len(self.i_hist), device=DEVICE)
        keep = self.i_hist & (torch.rand(len(all_i), device=DEVICE) >= self.id_dropout if train else True)
        x = torch.cat([n.iid(all_i) * keep[:, None], n.genre(self.genres), n.dec(self.dec)], 1)
        return F.normalize(n.item_mlp(x), dim=1)

    def _epoch(self, data, opt, rng):
        u_all, i_all = data.X.nonzero()
        perm = rng.permutation(len(u_all))
        total, n = 0.0, 0
        for b in range(0, len(perm), self.batch_size):
            idx = perm[b:b + self.batch_size]
            u, i = torch.as_tensor(u_all[idx], device=DEVICE), torch.as_tensor(i_all[idx], dtype=torch.long, device=DEVICE)
            logits = self._users(u, i, True) @ self._items(True).T / self.temperature
            loss = F.cross_entropy(logits, i)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        return total / n

    @torch.no_grad()
    def _embeddings(self):
        U = torch.cat([self._users(torch.arange(b, min(b + 2048, len(self.u_hist)), device=DEVICE))
                       for b in range(0, len(self.u_hist), 2048)])
        return U, self._items(), 0.0


# ---------- LightGCN ----------

class _Emb(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.E = nn.Embedding(n, dim)
        nn.init.normal_(self.E.weight, std=0.1)


class LightGCN(TorchRecommender):
    # Граф «пользователь — фильм»: E⁽ᵏ⁺¹⁾ = Â E⁽ᵏ⁾, Â = D^(−1/2) A D^(−1/2); итоговый эмбеддинг — среднее по слоям
    # (He et al. 2020). Функция потерь BPR + L2 на исходные эмбеддинги.
    name = "LightGCN"

    def __init__(self, dim=64, layers=3, reg=1e-4, **kw):
        super().__init__(**kw)
        self.dim, self.layers, self.reg = dim, layers, reg

    def _setup(self, data):
        n_u, n_i = data.n_users, data.n_items
        u, i = data.X.nonzero()
        rows = np.concatenate([u, i + n_u])
        cols = np.concatenate([i + n_u, u])
        deg = np.bincount(rows, minlength=n_u + n_i).astype(np.float32)
        val = 1.0 / np.sqrt(deg[rows] * deg[cols])
        self.A = torch.sparse_coo_tensor(np.vstack([rows, cols]), val, (n_u + n_i, n_u + n_i),
                                         dtype=torch.float32, device=DEVICE).coalesce()
        self.n_u = n_u
        self.net = _Emb(n_u + n_i, self.dim).to(DEVICE)

    def _propagate(self):
        E = self.net.E.weight
        out = [E]
        for _ in range(self.layers):
            E = torch.sparse.mm(self.A, E)
            out.append(E)
        return torch.stack(out).mean(0)

    def _epoch(self, data, opt, rng):
        total, n = 0.0, 0
        for u, i, j in _bpr_batches(data.X, self.batch_size, rng):
            u, i, j = (torch.as_tensor(x, device=DEVICE) for x in (u, i, j))
            E = self._propagate()
            eu, ei, ej = E[u], E[self.n_u + i], E[self.n_u + j]
            bpr = -F.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
            E0 = self.net.E.weight
            l2 = (E0[u].pow(2).sum() + E0[self.n_u + i].pow(2).sum() + E0[self.n_u + j].pow(2).sum()) / (2 * len(u))
            loss = bpr + self.reg * l2
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        return total / n

    @torch.no_grad()
    def _embeddings(self):
        E = self._propagate()
        return E[:self.n_u], E[self.n_u:], 0.0
