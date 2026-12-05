"""
Hybrid recommender for MovieLens-style data.

One object that answers every situation of the project:

| user            | movie           | what is used                                                         |
|-----------------|-----------------|----------------------------------------------------------------------|
| known           | known           | SVD (biases + latent factors)                                        |
| known           | new / very rare | SVD user vector + movie vector estimated from similar movies (content)|
| new, has ratings| known / new     | "fold-in": user vector solved from the few ratings, same movie logic  |
| new, no ratings | known / new     | popularity (damped average), optional genre filter                    |

The object only needs numpy / pandas / scipy (Surprise is used in the notebook to fit the SVD).
"""
import joblib
import numpy as np
import pandas as pd
from scipy import sparse


class HybridRecommender:
    RATING_MIN = 0.5
    RATING_MAX = 5.0

    def __init__(self, mu, user_ids, P, bu, item_ids, Q_own, b_own, n_ratings, rating_sum,
                 X_content, genre_names, G, titles, seen=None,
                 k_neighbors=20, smooth_c=5.0, warm_min=20, cold_cutoff=200,
                 fold_lambda=10.0, pop_beta=0.0, pop_prior=50.0, cold_min_ratings=50,
                 use_content=True, reserve_new=0):
        self.mu = float(mu)
        self.user_index = pd.Index(np.asarray(user_ids))
        self.P = np.asarray(P, dtype=np.float32)
        self.bu = np.asarray(bu, dtype=np.float32)
        self.item_ids = np.asarray(item_ids)
        self.item_index = pd.Index(self.item_ids)
        self.Q_own = np.asarray(Q_own, dtype=np.float32)
        self.b_own = np.asarray(b_own, dtype=np.float32)
        self.n_ratings = np.asarray(n_ratings, dtype=np.int64)
        self.rating_sum = np.asarray(rating_sum, dtype=np.float64)
        self.X = sparse.csr_matrix(X_content)
        self.genre_names = list(genre_names)
        self.G = np.asarray(G, dtype=np.int8)
        self.titles = np.asarray(titles)
        self.seen = seen                    # csr (known users x items) of rated items, optional
        self.n_factors = self.Q_own.shape[1]

        self.k_neighbors = k_neighbors
        self.smooth_c = smooth_c
        self.warm_min = warm_min
        self.cold_cutoff = cold_cutoff
        self.fold_lambda = fold_lambda
        self.pop_beta = pop_beta
        self.pop_prior = pop_prior
        self.cold_min_ratings = cold_min_ratings
        self.use_content = use_content
        self.reserve_new = reserve_new

        self._est_cache = {}
        self._rebuild()

    # ------------------------------------------------------------------ item parameters
    def _content_estimates(self, k):
        """Movie parameters estimated from the most similar *warm* movies (TF-IDF cosine)."""
        if k in self._est_cache:
            return self._est_cache[k]
        n_items = len(self.item_ids)
        targets = np.where(self.n_ratings < self.cold_cutoff)[0]
        pool = np.where(self.n_ratings >= self.warm_min)[0]
        est_b = np.zeros(len(targets), dtype=np.float32)
        est_q = np.zeros((len(targets), self.n_factors), dtype=np.float32)
        if len(pool) > 0 and k > 0 and len(targets) > 0:
            kk = min(k, len(pool))
            x_pool_t = self.X[pool].T.tocsr()
            b_pool, q_pool = self.b_own[pool], self.Q_own[pool]
            pool_col = np.full(n_items, -1, dtype=np.int64)
            pool_col[pool] = np.arange(len(pool))
            chunk = 1000
            for s in range(0, len(targets), chunk):
                t = targets[s:s + chunk]
                sim = (self.X[t] @ x_pool_t).toarray().astype(np.float32)
                cols = pool_col[t]
                has_self = cols >= 0
                sim[np.where(has_self)[0], cols[has_self]] = 0.0          # a movie is not its own neighbour
                top = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
                w = np.maximum(np.take_along_axis(sim, top, axis=1), 0.0)
                den = w.sum(axis=1, keepdims=True)
                wn = np.divide(w, den, out=np.zeros_like(w), where=den > 0)
                est_b[s:s + len(t)] = (wn * b_pool[top]).sum(axis=1)
                est_q[s:s + len(t)] = np.einsum("ik,ikf->if", wn, q_pool[top])
        self._est_cache[k] = (targets, est_b, est_q)
        return self._est_cache[k]

    def _rebuild(self):
        Q = self.Q_own.copy()
        b = self.b_own.copy()
        if self.use_content and self.k_neighbors > 0:
            targets, est_b, est_q = self._content_estimates(self.k_neighbors)
            n_t = self.n_ratings[targets].astype(np.float64)
            w_own = (n_t / np.maximum(n_t + self.smooth_c, 1e-9)).astype(np.float32)   # 0 for movies with no ratings
            Q[targets] = w_own[:, None] * self.Q_own[targets] + (1 - w_own)[:, None] * est_q
            b[targets] = w_own * self.b_own[targets] + (1 - w_own) * est_b
        self.Q, self.b = Q, b
        norm = np.linalg.norm(Q, axis=1, keepdims=True)
        self.Qn = Q / np.maximum(norm, 1e-9)
        n = self.n_ratings.astype(np.float64)
        self.pop_score = (self.rating_sum + self.pop_prior * self.mu) / (n + self.pop_prior)   # damped average rating
        self.pop_term = np.log1p(n) / max(np.log1p(n.max()), 1e-9)                              # 0..1

    def set_params(self, **kw):
        rebuild = False
        for key, value in kw.items():
            if not hasattr(self, key):
                raise AttributeError(key)
            if key in ("k_neighbors", "smooth_c", "use_content", "warm_min", "cold_cutoff") and getattr(self, key) != value:
                rebuild = True
                if key in ("warm_min", "cold_cutoff"):
                    self._est_cache = {}
            setattr(self, key, value)
        if rebuild:
            self._rebuild()
        return self

    # ------------------------------------------------------------------ helpers
    def item_pos(self, movie_ids):
        return self.item_index.get_indexer(np.asarray(movie_ids))

    def user_pos(self, user_ids):
        return self.user_index.get_indexer(np.asarray(user_ids))

    def _clip(self, x):
        return np.clip(x, self.RATING_MIN, self.RATING_MAX)

    # ------------------------------------------------------------------ users
    def fold_in(self, user_ratings, lam=None):
        """User bias + vector solved (ridge) from a few ratings {movie_id: rating}."""
        lam = self.fold_lambda if lam is None else lam
        items, ratings = zip(*(user_ratings.items() if isinstance(user_ratings, dict) else user_ratings))
        pos = self.item_pos(items)
        ok = pos >= 0
        if ok.sum() == 0:
            return 0.0, np.zeros(self.n_factors, dtype=np.float32)
        pos, r = pos[ok], np.asarray(ratings, dtype=np.float64)[ok]
        X = np.column_stack([np.ones(len(pos)), self.Q[pos].astype(np.float64)])
        t = r - self.mu - self.b[pos]
        A = X.T @ X + lam * np.eye(X.shape[1])
        theta = np.linalg.solve(A, X.T @ t)
        return float(theta[0]), theta[1:].astype(np.float32)

    def user_params(self, user_id=None, user_ratings=None):
        """Returns (user bias, user vector, case) with case in {known, folded, cold}."""
        if user_id is not None:
            up = self.user_pos([user_id])[0]
            if up >= 0:
                return float(self.bu[up]), self.P[up], "known"
        if user_ratings:
            bu, pu = self.fold_in(user_ratings)
            return bu, pu, "folded"
        return 0.0, np.zeros(self.n_factors, dtype=np.float32), "cold"

    # ------------------------------------------------------------------ rating prediction
    def predict_batch(self, user_ids, movie_ids):
        """Vectorised predictions for known/unknown ids (unknown user -> no personal part)."""
        up, ip = self.user_pos(user_ids), self.item_pos(movie_ids)
        est = np.full(len(up), self.mu, dtype=np.float64)
        ku, ki = up >= 0, ip >= 0
        est[ku] += self.bu[up[ku]]
        est[ki] += self.b[ip[ki]]
        both = ku & ki
        est[both] += np.einsum("ij,ij->i", self.P[up[both]], self.Q[ip[both]])
        return self._clip(est).astype(np.float32)

    def predict_user_items(self, user_id, movie_ids, user_ratings=None):
        """One user, many movies (vectorised)."""
        bu, pu, _ = self.user_params(user_id, user_ratings)
        ip = self.item_pos(movie_ids)
        known = ip >= 0
        c = np.maximum(ip, 0)
        est = self.mu + bu + np.where(known, self.b[c] + self.Q[c] @ pu, 0.0)
        return self._clip(est).astype(np.float32)

    def case_of(self, user_id, movie_id, user_ratings=None):
        u = "known user" if self.user_pos([user_id])[0] >= 0 else ("new user with ratings" if user_ratings else "new user")
        ip = self.item_pos([movie_id])[0]
        if ip < 0:
            m = "movie not in catalogue"
        elif self.n_ratings[ip] == 0:
            m = "new movie"
        elif self.n_ratings[ip] < self.warm_min:
            m = "rare movie"
        else:
            m = "known movie"
        return f"{u} / {m}"

    def predict(self, user_id, movie_id, user_ratings=None):
        bu, pu, _ = self.user_params(user_id, user_ratings)
        ip = self.item_pos([movie_id])[0]
        est = self.mu + bu
        if ip >= 0:
            est += self.b[ip] + float(pu @ self.Q[ip])
        return float(self._clip(est))

    # ------------------------------------------------------------------ recommendation
    def known_user_scores(self, user_ids):
        """(users x movies) predicted ratings for users known to the SVD (used by the evaluation)."""
        up = self.user_pos(user_ids)
        if (up < 0).any():
            raise ValueError("all users must be known")
        return self.mu + self.bu[up][:, None] + self.b[None, :] + self.P[up] @ self.Q.T

    def _genre_mask(self, genres):
        if not genres:
            return np.ones(len(self.item_ids), dtype=bool)
        lookup = {g.lower(): i for i, g in enumerate(self.genre_names)}
        cols = [lookup[g.lower()] for g in genres if g.lower() in lookup]
        if not cols:
            return np.ones(len(self.item_ids), dtype=bool)
        return self.G[:, cols].any(axis=1)

    def recommend(self, user_id=None, user_ratings=None, genres=None, top_n=10, exclude=None,
                  include_new_movies=True, min_ratings=0, pop_beta=None, reserve_new=None):
        """Top-N movies.

        known user / new user with ratings -> personalised (predicted rating + beta * popularity term).
        new user without ratings           -> damped-average popularity (optionally filtered by genres).
        reserve_new: number of slots (at the end of the list) kept for the best-predicted new / rare movies,
                     so that a movie that has just arrived can be shown before it has collected ratings.
        """
        beta = self.pop_beta if pop_beta is None else pop_beta
        r_new = self.reserve_new if reserve_new is None else reserve_new
        bu, pu, case = self.user_params(user_id, user_ratings)
        mask = self._genre_mask(genres) & (self.n_ratings >= min_ratings)
        if not include_new_movies:
            mask &= self.n_ratings > 0

        banned = []
        if exclude:
            banned.append(self.item_pos(list(exclude)))
        if user_ratings:
            keys = user_ratings.keys() if isinstance(user_ratings, dict) else [k for k, _ in user_ratings]
            banned.append(self.item_pos(list(keys)))
        if case == "known" and self.seen is not None:
            row = self.user_pos([user_id])[0]
            banned.append(self.seen.indices[self.seen.indptr[row]:self.seen.indptr[row + 1]])
        for arr in banned:
            arr = np.asarray(arr)
            mask[arr[arr >= 0]] = False

        if case == "cold":
            mask &= self.n_ratings >= self.cold_min_ratings
            score = np.where(mask, self.pop_score, -np.inf)
            top = np.argsort(-score)[:top_n]
            top = top[np.isfinite(score[top])]
            expected, source = self.pop_score[top], "popularity"
        else:
            pred = self.mu + bu + self.b + self.Q @ pu
            score = np.where(mask, pred + beta * self.pop_term, -np.inf)
            order = np.argsort(-score)
            if r_new > 0 and include_new_movies:
                new_scores = np.where(mask & (self.n_ratings < self.warm_min), pred, -np.inf)
                new_top = np.argsort(-new_scores)[:r_new]
                new_top = new_top[np.isfinite(new_scores[new_top])]
                taken = set(new_top.tolist())
                main = np.array([i for i in order[:top_n + len(new_top)] if np.isfinite(score[i]) and i not in taken][:top_n - len(new_top)], dtype=np.int64)
                top = np.concatenate([main, new_top]).astype(np.int64)
            else:
                top = order[:top_n]
                top = top[np.isfinite(score[top])]
            expected, source = pred[top], "personalised"
        return pd.DataFrame({
            "movieId": self.item_ids[top],
            "title": self.titles[top],
            "expected_rating": np.round(self._clip(expected), 3),
            "n_ratings": self.n_ratings[top],
            "source": source,
        }).reset_index(drop=True)

    def similar_movies(self, movie_id, top_n=10, alpha=0.5):
        """alpha * latent cosine + (1 - alpha) * content cosine. Works for new movies too."""
        pos = self.item_pos([movie_id])[0]
        if pos < 0:
            raise KeyError(f"movie {movie_id} is not in the catalogue")
        latent = self.Qn @ self.Qn[pos]
        content = (self.X @ self.X[pos].T).toarray().ravel()
        score = alpha * latent + (1 - alpha) * content
        score[pos] = -np.inf
        top = np.argsort(-score)[:top_n]
        return pd.DataFrame({
            "movieId": self.item_ids[top],
            "title": self.titles[top],
            "similarity": np.round(score[top], 4),
            "n_ratings": self.n_ratings[top],
        }).reset_index(drop=True)

    # ------------------------------------------------------------------ build / save
    @staticmethod
    def svd_arrays(algo):
        """Plain arrays of a fitted Surprise SVD (small, unlike the full Surprise object)."""
        ts = algo.trainset
        return {"mu": float(ts.global_mean),
                "user_ids": np.array([ts.to_raw_uid(i) for i in ts.all_users()]),
                "P": np.asarray(algo.pu, dtype=np.float32), "bu": np.asarray(algo.bu, dtype=np.float32),
                "item_ids": np.array([ts.to_raw_iid(i) for i in ts.all_items()]),
                "Q": np.asarray(algo.qi, dtype=np.float32), "b": np.asarray(algo.bi, dtype=np.float32)}

    @classmethod
    def from_arrays(cls, arrays, train_df, catalog, X_content, **hp):
        """catalog: DataFrame sorted by movieId (one row per movie) with movieId, title and genre_* columns.
        X_content: content matrix whose rows are aligned with the catalog rows.
        train_df: the ratings the SVD was fitted on (used for counts and for the 'already seen' lists)."""
        assert catalog["movieId"].is_monotonic_increasing and catalog["movieId"].is_unique, "catalog must be sorted by movieId"
        assert X_content.shape[0] == len(catalog), "X_content rows must match the catalog"
        catalog = catalog.reset_index(drop=True)
        item_ids = catalog["movieId"].values
        item_index = pd.Index(item_ids)

        user_ids = arrays["user_ids"]
        pos = item_index.get_indexer(arrays["item_ids"])
        keep = pos >= 0
        f = arrays["Q"].shape[1]
        Q_own = np.zeros((len(item_ids), f), dtype=np.float32)
        b_own = np.zeros(len(item_ids), dtype=np.float32)
        Q_own[pos[keep]] = arrays["Q"][keep]
        b_own[pos[keep]] = arrays["b"][keep]

        tr_item = item_index.get_indexer(train_df["movieId"].values)
        ok = tr_item >= 0
        n_ratings = np.bincount(tr_item[ok], minlength=len(item_ids))
        rating_sum = np.bincount(tr_item[ok], weights=train_df["rating"].values[ok].astype("float64"), minlength=len(item_ids))

        tr_user = pd.Index(user_ids).get_indexer(train_df["userId"].values)
        ok2 = ok & (tr_user >= 0)
        seen = sparse.csr_matrix((np.ones(ok2.sum(), dtype=np.int8), (tr_user[ok2], tr_item[ok2])),
                                 shape=(len(user_ids), len(item_ids)))

        genre_cols = [c for c in catalog.columns if c.startswith("genre_")]
        return cls(mu=arrays["mu"], user_ids=user_ids, P=arrays["P"], bu=arrays["bu"],
                   item_ids=item_ids, Q_own=Q_own, b_own=b_own, n_ratings=n_ratings, rating_sum=rating_sum,
                   X_content=X_content, genre_names=[c.replace("genre_", "") for c in genre_cols],
                   G=catalog[genre_cols].values, titles=catalog["title"].values, seen=seen, **hp)

    @classmethod
    def from_surprise(cls, algo, train_df, catalog, X_content, **hp):
        return cls.from_arrays(cls.svd_arrays(algo), train_df, catalog, X_content, **hp)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
