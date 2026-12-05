"""
Ensemble on top of HybridRecommender.

Members (all predict a rating):
  1. SVD hybrid (HybridRecommender: SVD + content for new movies + fold-in for new users)
  2. Bias baseline (global mean + damped user bias + damped movie bias)
  3. Random Forest   - learns the *residual* of the SVD from user / movie / genre / time features
  4. XGBoost         - same, gradient boosted

A non-negative linear blender (one per situation) mixes the four predictions:
  group 0: known user, known movie      group 1: new user      group 2: known user, rare / new movie

The user / movie statistics come from a *snapshot* of the training period, so the ensemble is trained and used in exactly
the same way: the past is known, the future is predicted.
"""
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from recommender import HybridRecommender

FEATURE_NAMES = ["svd_pred", "bias_pred", "u_n", "u_mean", "u_std", "u_pos", "m_n", "m_mean", "m_damped", "m_pos",
                 "genre_aff", "n_genres", "release_year", "user_known", "movie_known"]
MEMBER_NAMES = ["SVD hybrid", "Bias baseline", "Random Forest", "XGBoost"]
GROUP_NAMES = {0: "known user, known movie", 1: "new user", 2: "known user, rare/new movie"}


class Snapshot:
    """What the ensemble knows about users and movies at a point in time (statistics of a training period)."""
    GENRE_PRIOR = 5.0

    def __init__(self, train_df, item_ids, G, release_year, genre_names, warm_min=20, bias_damp=10.0, positive=4.0):
        self.item_index = pd.Index(item_ids)
        self.warm_min, self.bias_damp = warm_min, bias_damp
        self.genre_names = list(genre_names)
        self.G = np.asarray(G, dtype=np.float32)
        ry = pd.Series(np.asarray(release_year, dtype="float64"))
        self.release_median = float(ry.median())
        self.release_year = ry.fillna(self.release_median).values.astype(np.float32)

        self.user_index = pd.Index(np.sort(train_df["userId"].unique()))
        u = self.user_index.get_indexer(train_df["userId"].values)
        i = self.item_index.get_indexer(train_df["movieId"].values)
        ok = i >= 0
        u, i = u[ok], i[ok]
        r = train_df["rating"].values[ok].astype("float64")
        nU, nI = len(self.user_index), len(self.item_index)
        self.mu = float(r.mean())
        self.pos_rate = float((r >= positive).mean())

        # users
        n_u = np.bincount(u, minlength=nU).astype(np.float64)
        s_u, s2_u = np.bincount(u, weights=r, minlength=nU), np.bincount(u, weights=r * r, minlength=nU)
        p_u = np.bincount(u, weights=(r >= positive).astype(float), minlength=nU)
        mean_u = s_u / np.maximum(n_u, 1)
        self.u_n = n_u.astype(np.float32)
        self.u_mean = mean_u.astype(np.float32)
        self.u_std = np.sqrt(np.maximum(s2_u / np.maximum(n_u, 1) - mean_u ** 2, 0)).astype(np.float32)
        self.u_pos = (p_u / np.maximum(n_u, 1)).astype(np.float32)

        # movies
        n_m = np.bincount(i, minlength=nI).astype(np.float64)
        s_m = np.bincount(i, weights=r, minlength=nI)
        p_m = np.bincount(i, weights=(r >= positive).astype(float), minlength=nI)
        self.m_n = n_m.astype(np.float32)
        self.m_mean = (s_m / np.maximum(n_m, 1)).astype(np.float32)
        self.m_damped = ((s_m + 10.0 * self.mu) / (n_m + 10.0)).astype(np.float32)
        self.m_pos = (p_m / np.maximum(n_m, 1)).astype(np.float32)

        # damped bias baseline
        bi = (s_m - self.mu * n_m) / (n_m + bias_damp)
        resid = r - self.mu - bi[i]
        bu = np.bincount(u, weights=resid, minlength=nU) / (n_u + bias_damp)
        self.bi, self.u_bias = bi.astype(np.float32), bu.astype(np.float32)

        # genre taste of every user: sum of ratings and number of ratings per genre
        R = sparse.csr_matrix((r.astype(np.float32), (u, i)), shape=(nU, nI))
        C = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (u, i)), shape=(nU, nI))
        self.gsum = np.asarray(R @ self.G, dtype=np.float32)
        self.gcnt = np.asarray(C @ self.G, dtype=np.float32)

    # ---------------------------------------------------------------- user side
    def user_fields(self, users):
        up = self.user_index.get_indexer(np.asarray(users))
        known = up >= 0
        c = np.maximum(up, 0)
        k = known[:, None]
        return {"known": known,
                "n": np.where(known, self.u_n[c], 0.0),
                "mean": np.where(known, self.u_mean[c], self.mu),
                "std": np.where(known, self.u_std[c], 0.0),
                "pos": np.where(known, self.u_pos[c], self.pos_rate),
                "bias": np.where(known, self.u_bias[c], 0.0),
                "gsum": np.where(k, self.gsum[c], 0.0),
                "gcnt": np.where(k, self.gcnt[c], 0.0)}

    def fields_from_ratings(self, ratings):
        """Profile of a new user built from a few ratings {movie_id: rating} (one row)."""
        items, r = zip(*(ratings.items() if isinstance(ratings, dict) else ratings))
        r = np.asarray(r, dtype=np.float64)
        pos = self.item_index.get_indexer(np.asarray(items))
        ok = pos >= 0
        gs = (r[ok, None] * self.G[pos[ok]]).sum(axis=0, keepdims=True)
        gc = self.G[pos[ok]].sum(axis=0, keepdims=True)
        resid = r[ok] - self.mu - self.bi[pos[ok]]
        return {"known": np.array([True]), "n": np.array([float(len(r))]), "mean": np.array([r.mean()]),
                "std": np.array([r.std()]), "pos": np.array([(r >= 4).mean()]),
                "bias": np.array([resid.sum() / (ok.sum() + self.bias_damp)]),
                "gsum": gs.astype(np.float32), "gcnt": gc.astype(np.float32)}

    @staticmethod
    def tile(fields, n):
        return {k: np.repeat(v, n, axis=0) for k, v in fields.items()}

    # ---------------------------------------------------------------- features
    def groups(self, known, ip):
        mk = ip >= 0
        warm = mk & (self.m_n[np.maximum(ip, 0)] >= self.warm_min)
        return np.where(~known, 1, np.where(warm, 0, 2)).astype(np.int8)

    def features(self, f, ip, svd_pred):
        mk = ip >= 0
        c = np.maximum(ip, 0)
        m_n = np.where(mk, self.m_n[c], 0.0)
        has = m_n > 0
        Gi = self.G[c] * mk[:, None]
        n_gen = Gi.sum(axis=1)
        user_g = (f["gsum"] + self.GENRE_PRIOR * f["mean"][:, None]) / (f["gcnt"] + self.GENRE_PRIOR)
        affinity = (Gi * (user_g - f["mean"][:, None])).sum(axis=1) / np.maximum(n_gen, 1.0)
        rel = np.where(mk, self.release_year[c], self.release_median)
        bias_pred = np.clip(self.mu + f["bias"] + np.where(mk, self.bi[c], 0.0), 0.5, 5.0)
        cols = [svd_pred, bias_pred, f["n"], f["mean"], f["std"], f["pos"], m_n,
                np.where(has, self.m_mean[c], self.mu), np.where(mk, self.m_damped[c], self.mu),
                np.where(has, self.m_pos[c], self.pos_rate), affinity, n_gen, rel,
                f["known"].astype(float), has.astype(float)]
        return np.column_stack(cols + [Gi]).astype(np.float32)

    def design_matrix(self, df, base_model, chunk=300_000):
        """Features, SVD predictions and group ids for every row of df (userId, movieId)."""
        parts, groups = [], []
        for s in range(0, len(df), chunk):
            part = df.iloc[s:s + chunk]
            users, movies = part["userId"].values, part["movieId"].values
            f = self.user_fields(users)
            ip = base_model.item_pos(movies)
            svd = base_model.predict_batch(users, movies)
            parts.append(self.features(f, ip, svd))
            groups.append(self.groups(f["known"], ip))
        return np.vstack(parts), np.concatenate(groups)

    @property
    def feature_names(self):
        return FEATURE_NAMES + ["genre_" + g for g in self.genre_names]


class EnsembleRecommender:
    def __init__(self, base, snapshot, rf, xgb, blend, use_ensemble_for_seeded=False):
        self.base, self.snapshot, self.rf, self.xgb = base, snapshot, rf, xgb
        self.blend = blend                      # {group id or -1: (coefficients for the 4 members, intercept)}
        self.use_ensemble_for_seeded = use_ensemble_for_seeded

    # ---------------------------------------------------------------- prediction from features
    def members_from_features(self, X):
        svd = X[:, 0].astype(np.float64)
        rf = np.clip(svd + self.rf.predict(X), 0.5, 5.0)
        xg = np.clip(svd + self.xgb.predict(X), 0.5, 5.0)
        return np.column_stack([svd, X[:, 1].astype(np.float64), rf, xg])

    def blend_members(self, M, groups):
        out = np.empty(len(M))
        for g in np.unique(groups):
            coef, intercept = self.blend.get(int(g), self.blend[-1])
            mask = groups == g
            out[mask] = M[mask] @ np.asarray(coef) + intercept
        return np.clip(out, 0.5, 5.0)

    def predict_batch(self, users, movies, years=None, return_members=False, chunk=300_000):
        # `years` is accepted for backward compatibility and ignored (the ensemble has no time features)
        users, movies = np.asarray(users), np.asarray(movies)
        outs, mems, grps = [], [], []
        for s in range(0, len(users), chunk):
            u, m = users[s:s + chunk], movies[s:s + chunk]
            f = self.snapshot.user_fields(u)
            ip = self.base.item_pos(m)
            X = self.snapshot.features(f, ip, self.base.predict_batch(u, m))
            g = self.snapshot.groups(f["known"], ip)
            M = self.members_from_features(X)
            outs.append(self.blend_members(M, g))
            mems.append(M)
            grps.append(g)
        if return_members:
            return np.concatenate(outs), np.vstack(mems), np.concatenate(grps)
        return np.concatenate(outs)

    # ---------------------------------------------------------------- one user, many movies
    def predict_for_user(self, user_id, user_ratings, movie_ids, year=None):
        movie_ids = np.asarray(movie_ids)
        known = self.snapshot.user_index.get_indexer([user_id])[0] >= 0 if user_id is not None else False
        seeded = (not known) and bool(user_ratings)
        svd = self.base.predict_user_items(user_id, movie_ids, user_ratings)
        if seeded and not self.use_ensemble_for_seeded:
            return svd                                   # the fold-in prediction is used as it is
        f = self.snapshot.fields_from_ratings(user_ratings) if seeded else self.snapshot.user_fields([user_id if known else -10 ** 9])
        f = self.snapshot.tile(f, len(movie_ids))
        ip = self.base.item_pos(movie_ids)
        X = self.snapshot.features(f, ip, svd)
        known_rows = np.zeros(len(movie_ids), dtype=bool) if seeded else f["known"]
        g = self.snapshot.groups(known_rows, ip)
        return self.blend_members(self.members_from_features(X), g)

    def predict(self, user_id, movie_id, user_ratings=None, year=None):
        return float(self.predict_for_user(user_id, user_ratings, [movie_id], year)[0])

    # ---------------------------------------------------------------- recommendation (candidates + re-ranking)
    def recommend(self, user_id=None, user_ratings=None, genres=None, top_n=10, candidates=200, exclude=None,
                  include_new_movies=True, min_ratings=0, pop_beta=None, reserve_new=None, year=None):
        base = self.base
        beta = base.pop_beta if pop_beta is None else pop_beta
        r_new = base.reserve_new if reserve_new is None else reserve_new
        known = user_id is not None and self.snapshot.user_index.get_indexer([user_id])[0] >= 0
        seeded = (not known) and bool(user_ratings)
        if seeded and not self.use_ensemble_for_seeded:
            return base.recommend(user_id, user_ratings, genres, top_n, exclude, include_new_movies, min_ratings, pop_beta, reserve_new)
        cand = base.recommend(user_id, user_ratings, genres, candidates, exclude, include_new_movies, min_ratings, pop_beta,
                              reserve_new=min(20, candidates // 10) if include_new_movies else 0)
        if cand.empty or cand["source"].iloc[0] == "popularity":
            return cand.head(top_n)
        movies = cand["movieId"].values
        pos = base.item_pos(movies)
        preds = self.predict_for_user(user_id, user_ratings, movies, year)
        score = preds + beta * base.pop_term[pos]
        order = np.argsort(-score)
        if r_new > 0 and include_new_movies:
            new_sel = [i for i in order if base.n_ratings[pos[i]] < base.warm_min][:r_new]
            main = [i for i in order if i not in set(new_sel)][:top_n - len(new_sel)]
            sel = np.array(main + new_sel, dtype=np.int64)
        else:
            sel = order[:top_n]
        out = cand.iloc[sel].copy()
        out["expected_rating"] = np.round(preds[sel], 3)
        out["source"] = "ensemble"
        return out.reset_index(drop=True)

    # ---------------------------------------------------------------- persistence
    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
