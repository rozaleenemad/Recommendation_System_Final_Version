"""Top-N evaluation helpers shared by the notebooks (same protocol as modeling.ipynb)."""
import numpy as np


def topk(scores, k):
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def rank_metrics(top, truth_sets, n_ratings, k, warm_min):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    p = r = nd = h = 0.0
    for row, truth in zip(top, truth_sets):
        hits = np.fromiter((i in truth for i in row), dtype=bool, count=len(row))
        nh = hits.sum()
        p += nh / k
        r += nh / len(truth)
        h += float(nh > 0)
        nd += (hits * disc[:len(row)]).sum() / disc[:min(len(truth), k)].sum()
    m = len(top)
    return {f"precision@{k}": p / m, f"recall@{k}": r / m, f"ndcg@{k}": nd / m, f"hit rate@{k}": h / m,
            "coverage %": 100 * len(np.unique(top)) / len(n_ratings),
            "avg popularity (log10 n)": float(np.log10(1 + n_ratings[top]).mean()),
            f"new/rare movies in top-{k} %": 100 * float((n_ratings[top] < warm_min).mean())}


def mask_rows(scores, seen, rows):
    for r, row in enumerate(rows):
        if row >= 0:
            scores[r, seen.indices[seen.indptr[row]:seen.indptr[row + 1]]] = -np.inf


def eval_users(future_df, model, known, n_users, seed, relevance):
    """Users with at least one liked movie in the future period, and those movies as catalogue positions."""
    rel = future_df[future_df["rating"] >= relevance]
    up = model.user_pos(rel["userId"].values)
    rel = rel[(up >= 0) if known else (up < 0)]
    pos = model.item_pos(rel["movieId"].values)
    rel = rel.assign(pos=pos)[pos >= 0]
    truth = rel.groupby("userId")["pos"].apply(set)
    users = truth.index.values
    if len(users) > n_users:
        users = np.random.default_rng(seed).choice(users, n_users, replace=False)
    return users, [truth[u] for u in users]


def topn_hybrid(model, users, truth, k, warm_min, beta=0.0, reserve_new=0):
    pred = model.known_user_scores(users).astype(np.float32)
    scores = pred + beta * model.pop_term[None, :]
    mask_rows(scores, model.seen, model.user_pos(users))
    if reserve_new > 0:
        new_scores = np.where((model.n_ratings < warm_min)[None, :], pred, -np.inf).astype(np.float32)
        mask_rows(new_scores, model.seen, model.user_pos(users))
        new_top = topk(new_scores, reserve_new)
        np.put_along_axis(scores, new_top, -np.inf, axis=1)
        top = np.hstack([topk(scores, k - reserve_new), new_top])
    else:
        top = topk(scores, k)
    return rank_metrics(top, truth, model.n_ratings, k, warm_min)


def topn_popularity(model, users, truth, score, k, warm_min):
    scores = np.tile(score.astype(np.float32), (len(users), 1))
    mask_rows(scores, model.seen, model.user_pos(users))
    return rank_metrics(topk(scores, k), truth, model.n_ratings, k, warm_min)


def per_user_metrics(top, truth_sets, k):
    """Precision, NDCG and hit for every user (needed for confidence intervals)."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    n = len(top)
    ndcg, prec, hit = np.zeros(n), np.zeros(n), np.zeros(n)
    for j, (row, truth) in enumerate(zip(top, truth_sets)):
        hits = np.fromiter((i in truth for i in row), dtype=bool, count=len(row))
        nh = hits.sum()
        prec[j], hit[j] = nh / k, float(nh > 0)
        ndcg[j] = (hits * disc[:len(row)]).sum() / disc[:min(len(truth), k)].sum()
    return {"ndcg": ndcg, "precision": prec, "hit": hit}


def paired_bootstrap(a, b, n_boot=2000, seed=42):
    """Mean of (b - a) per user and its 95 percent bootstrap interval (users are resampled)."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 200):
        idx = rng.integers(0, len(d), size=(min(200, n_boot - i), len(d)))
        means[i:i + len(idx)] = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def top_hybrid(model, users, k, warm_min, beta=0.0, reserve_new=0):
    """Top-k lists of the SVD hybrid (same scoring as topn_hybrid, but returns the lists)."""
    pred = model.known_user_scores(users).astype(np.float32)
    scores = pred + beta * model.pop_term[None, :]
    mask_rows(scores, model.seen, model.user_pos(users))
    if reserve_new > 0:
        new_scores = np.where((model.n_ratings < warm_min)[None, :], pred, -np.inf).astype(np.float32)
        mask_rows(new_scores, model.seen, model.user_pos(users))
        new_top = topk(new_scores, reserve_new)
        np.put_along_axis(scores, new_top, -np.inf, axis=1)
        return np.hstack([topk(scores, k - reserve_new), new_top])
    return topk(scores, k)


def top_popularity(model, users, score, k):
    scores = np.tile(score.astype(np.float32), (len(users), 1))
    mask_rows(scores, model.seen, model.user_pos(users))
    return topk(scores, k)


def chunked(fn, users, size=1000):
    """Apply fn(user_chunk) -> (n, k) lists and stack the results (keeps the score matrices small)."""
    return np.vstack([fn(users[s:s + size]) for s in range(0, len(users), size)])
