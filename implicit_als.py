"""
Implicit-feedback ALS for Top-N ranking, and its blend with the SVD hybrid.

Why: the SVD is trained to predict the *value* of a rating. Top-N asks a different question ("which movies will this user
watch and like?"). ALS on implicit feedback learns from *which movies each user rated* (confidence weighted) and ranks
rated movies above the unrated ones, which is the ranking objective.

ALSRecommender   the factor model (fit with the `implicit` library, fold-in for new users is our own small solver)
BlendedTopN      score = w * z(ALS score) + (1 - w) * z(hybrid score), where the hybrid score is the SVD predicted rating plus
                 the popularity term (beta) of HybridRecommender. w = 0 is the hybrid itself, w = 1 is ALS alone.
                 Movies the model cannot judge (new / very rare) enter through reserved slots at the end of the list.
"""
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

VARIANTS = ("all", "liked", "liked_graded", "graded")


def _values(ratings, variant, positive=4.0):
    """Confidence value of every rating and a mask of the ratings that count as a positive signal."""
    r = np.asarray(ratings, dtype=np.float32)
    if variant == "all":                      # any rating is a positive signal
        return np.ones(len(r), dtype=np.float32), np.ones(len(r), dtype=bool)
    if variant == "liked":                    # only ratings >= positive
        return np.ones(len(r), dtype=np.float32), r >= positive
    if variant == "liked_graded":             # only ratings >= positive; the higher the rating, the stronger the signal
        return (1.0 + (r - positive)).astype(np.float32), r >= positive
    if variant == "graded":                   # higher rating = higher confidence
        return r / 5.0, np.ones(len(r), dtype=bool)
    raise ValueError(f"unknown variant {variant}")


class ALSRecommender:
    def __init__(self, user_ids, X, Y, seen, item_ids, n_ratings, variant, alpha, regularization, positive=4.0):
        self.user_index = pd.Index(np.asarray(user_ids))
        self.item_ids = np.asarray(item_ids)
        self.item_index = pd.Index(self.item_ids)
        self.X = np.asarray(X, dtype=np.float32)
        self.Y = np.asarray(Y, dtype=np.float32)
        self.YtY = (self.Y.T.astype(np.float64) @ self.Y.astype(np.float64))
        self.seen = seen                      # csr (users x items): every rated movie
        self.n_ratings = np.asarray(n_ratings, dtype=np.int64)
        self.variant, self.alpha, self.regularization, self.positive = variant, alpha, regularization, positive

    @classmethod
    def fit(cls, train_df, item_ids, variant="all", factors=64, regularization=0.05, alpha=20.0, iterations=15,
            seed=42, positive=4.0, threads=0):
        from implicit.cpu.als import AlternatingLeastSquares
        user_ids = np.sort(train_df["userId"].unique())
        user_index, item_index = pd.Index(user_ids), pd.Index(item_ids)
        u = user_index.get_indexer(train_df["userId"].values)
        i = item_index.get_indexer(train_df["movieId"].values)
        ok = i >= 0
        u, i, r = u[ok], i[ok], train_df["rating"].values[ok]
        shape = (len(user_ids), len(item_ids))
        seen = sparse.csr_matrix((np.ones(len(u), dtype=np.int8), (u, i)), shape=shape)
        value, keep = _values(r, variant, positive)
        interactions = sparse.csr_matrix((value[keep], (u[keep], i[keep])), shape=shape)
        model = AlternatingLeastSquares(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations,
                                        random_state=seed, calculate_training_loss=False, num_threads=threads)
        model.fit(interactions, show_progress=False)
        n_ratings = np.bincount(i, minlength=len(item_ids))
        return cls(user_ids, model.user_factors, model.item_factors, seen, item_ids, n_ratings, variant, alpha, regularization, positive)

    # ------------------------------------------------------------------ users
    def user_pos(self, users):
        return self.user_index.get_indexer(np.asarray(users))

    def score_known(self, users):
        up = self.user_pos(users)
        if (up < 0).any():
            raise ValueError("all users must be known to the ALS model")
        return self.X[up] @ self.Y.T

    def fold_in(self, user_ratings):
        """User vector for a new user from {movie_id: rating}; None when no rating counts as a positive signal."""
        items, ratings = zip(*(user_ratings.items() if isinstance(user_ratings, dict) else user_ratings))
        pos = self.item_index.get_indexer(np.asarray(items))
        ok = pos >= 0
        value, keep = _values(np.asarray(ratings, dtype=np.float64)[ok], self.variant, self.positive)
        pos = pos[ok][keep]
        if len(pos) == 0:
            return None
        c = (self.alpha * value[keep]).astype(np.float64)
        Ys = self.Y[pos].astype(np.float64)
        A = self.YtY + (Ys.T * (c - 1.0)) @ Ys + self.regularization * np.eye(self.Y.shape[1])
        b = (Ys * c[:, None]).sum(axis=0)
        return np.linalg.solve(A, b).astype(np.float32)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def _normalize(M, cols, mode="z"):
    """Put the scores of one user on a common scale, looking only at the movies in `cols`.
    z    : (x - mean) / std     (sensitive to a few very large scores)
    rank : position in the ranking, 0..1   (robust)"""
    sub = M[:, cols]
    if mode == "rank":
        ranks = np.argsort(np.argsort(sub, axis=1), axis=1).astype(np.float32) / max(sub.shape[1] - 1, 1)
        out = np.zeros(M.shape, dtype=np.float32)
        out[:, cols] = ranks
        return out
    return ((M - sub.mean(axis=1, keepdims=True)) / (sub.std(axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def _topk(scores, k):
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


class BlendedTopN:
    def __init__(self, hybrid, als, weight=0.5, min_ratings=5, reserve_new=2, beta=None, norm="z", weight_new=None):
        self.hybrid, self.als = hybrid, als
        self.weight = weight                                        # ALS weight for users the ALS knows
        self.weight_new = weight if weight_new is None else weight_new   # ALS weight for new users who give a few ratings
        self.min_ratings, self.reserve_new, self.norm = min_ratings, reserve_new, norm
        self.beta = hybrid.pop_beta if beta is None else beta

    # ------------------------------------------------------------------ batch (evaluation, known users)
    def components(self, users, beta=None, norm=None):
        """Normalised ALS and hybrid scores of known users (the part of the blend that does not depend on the weight)."""
        h, a = self.hybrid, self.als
        beta = self.beta if beta is None else beta
        norm = self.norm if norm is None else norm
        elig = h.n_ratings >= self.min_ratings
        svd = h.known_user_scores(users).astype(np.float32)
        hybrid_scores = svd + beta * h.pop_term[None, :].astype(np.float32)
        return _normalize(a.score_known(users), elig, norm), _normalize(hybrid_scores, elig, norm), svd, elig

    def top_from_components(self, users, comps, k, weight=None, reserve_new=None):
        h, a = self.hybrid, self.als
        weight = self.weight if weight is None else weight
        r_new = self.reserve_new if reserve_new is None else reserve_new
        als_n, hyb_n, svd, elig = comps
        if weight >= 1:
            score = als_n.copy()
        elif weight <= 0:
            score = hyb_n.copy()
        else:
            score = weight * als_n + (1 - weight) * hyb_n
        score[:, ~elig] = -np.inf
        up = a.user_pos(users)
        for r, row in enumerate(up):
            score[r, a.seen.indices[a.seen.indptr[row]:a.seen.indptr[row + 1]]] = -np.inf
        if r_new > 0:
            new_scores = np.where((h.n_ratings < h.warm_min)[None, :], svd, -np.inf).astype(np.float32)
            for r, row in enumerate(up):
                new_scores[r, a.seen.indices[a.seen.indptr[row]:a.seen.indptr[row + 1]]] = -np.inf
            new_top = _topk(new_scores, r_new)
            np.put_along_axis(score, new_top, -np.inf, axis=1)
            return np.hstack([_topk(score, k - r_new), new_top])
        return _topk(score, k)

    def batch_top(self, users, k, weight=None, reserve_new=None, beta=None, norm=None):
        return self.top_from_components(users, self.components(users, beta, norm), k, weight, reserve_new)

    # ------------------------------------------------------------------ one user (API)
    def recommend(self, user_id=None, user_ratings=None, genres=None, top_n=10, exclude=None,
                  include_new_movies=True, weight=None, reserve_new=None):
        h, a = self.hybrid, self.als
        r_new = self.reserve_new if reserve_new is None else reserve_new
        row = a.user_pos([user_id])[0] if user_id is not None else -1
        if weight is None:
            weight = self.weight if row >= 0 else self.weight_new
        banned = []
        if row >= 0:
            x = a.X[row]
            banned.append(a.seen.indices[a.seen.indptr[row]:a.seen.indptr[row + 1]])
        elif user_ratings:
            x = a.fold_in(user_ratings)
            keys = user_ratings.keys() if isinstance(user_ratings, dict) else [k for k, _ in user_ratings]
            banned.append(h.item_pos(list(keys)))
        else:
            x = None
        if x is None and weight > 0:        # new user without usable ratings: popularity / hybrid fold-in
            return h.recommend(user_id, user_ratings, genres, top_n, exclude, include_new_movies, 0, None, reserve_new)
        if exclude:
            banned.append(h.item_pos(list(exclude)))

        bu, pu, _ = h.user_params(user_id, user_ratings)
        svd = (h.mu + bu + h.b + h.Q @ pu)[None, :].astype(np.float32)
        hybrid_s = svd + self.beta * h.pop_term[None, :].astype(np.float32)
        als_s = (a.Y @ x)[None, :].astype(np.float32) if x is not None else np.zeros_like(svd)
        base = h._genre_mask(genres).copy()
        for arr in banned:
            arr = np.asarray(arr)
            base[arr[arr >= 0]] = False
        elig_cols = h.n_ratings >= self.min_ratings
        if weight >= 1:
            mixed = _normalize(als_s, elig_cols, self.norm)
        elif weight <= 0:
            mixed = _normalize(hybrid_s, elig_cols, self.norm)
        else:
            mixed = weight * _normalize(als_s, elig_cols, self.norm) + (1 - weight) * _normalize(hybrid_s, elig_cols, self.norm)
        score = np.where(base & elig_cols, mixed[0], -np.inf)
        order = np.argsort(-score)
        if r_new > 0 and include_new_movies:
            new_scores = np.where(base & (h.n_ratings < h.warm_min), svd[0], -np.inf)
            new_top = np.argsort(-new_scores)[:r_new]
            new_top = new_top[np.isfinite(new_scores[new_top])]
            taken = set(new_top.tolist())
            main = [i for i in order[:top_n + len(new_top)] if np.isfinite(score[i]) and i not in taken][:top_n - len(new_top)]
            top = np.array(main + new_top.tolist(), dtype=np.int64)
        else:
            top = order[:top_n]
            top = top[np.isfinite(score[top])]
        return pd.DataFrame({
            "movieId": h.item_ids[top],
            "title": h.titles[top],
            "expected_rating": np.round(np.clip(svd[0][top], 0.5, 5.0), 3),
            "n_ratings": h.n_ratings[top],
            "source": "als" if weight >= 1 else ("als+svd" if weight > 0 else "svd"),
        }).reset_index(drop=True)
