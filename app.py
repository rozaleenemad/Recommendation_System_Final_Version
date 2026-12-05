"""
Movie recommender demo (Streamlit).

Run from the project folder:   streamlit run app.py

Needs: artifacts/hybrid/hybrid_recommender.joblib (written by modeling.ipynb),
       data/processed/movies_cleaned.csv, and recommender.py / ensemble.py / config.py next to this file.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from config import ARTIFACTS, DATA_PROCESSED
from recommender import HybridRecommender

MODEL_DIR = ARTIFACTS / "hybrid"
RATING_VALUES = [round(0.5 * i, 1) for i in range(1, 11)]
ONBOARDING_TARGET = 10          # ratings after which a new user is "well served" (see the Results tab)
MODE_KNOWN = "Known user (id)"
MODE_SEEDS = "New user with the ratings from tab 1"
MODE_COLD = "New user without ratings"

st.set_page_config(page_title="Movie recommender demo", layout="wide")


# ----------------------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the model ...")
def load_model():
    return HybridRecommender.load(MODEL_DIR / "hybrid_recommender.joblib")


@st.cache_resource(show_spinner="Loading the ensemble ...")
def load_ensemble():
    from ensemble import EnsembleRecommender
    return EnsembleRecommender.load(MODEL_DIR / "ensemble_recommender.joblib")


@st.cache_data
def load_catalog(item_ids):
    df = pd.read_csv(DATA_PROCESSED / "movies_cleaned.csv", usecols=["movieId", "title", "release_year", "genres"])
    df = df.set_index("movieId").reindex(item_ids).reset_index()
    year = df["release_year"].apply(lambda y: f" ({int(y)})" if pd.notna(y) else "")
    df["label"] = df["title"].fillna("Unknown") + year
    dup = df["label"].duplicated(keep=False)
    df.loc[dup, "label"] = df.loc[dup, "label"] + " [id " + df.loc[dup, "movieId"].astype(str) + "]"
    df["genres"] = df["genres"].fillna("")
    df["label_lower"] = df["label"].str.lower()
    return df


def read_csv_safe(name):
    path = MODEL_DIR / name
    return pd.read_csv(path) if path.exists() else None


if not (MODEL_DIR / "hybrid_recommender.joblib").exists():
    st.error("Model file not found. Run modeling.ipynb first (it writes artifacts/hybrid/hybrid_recommender.joblib).")
    st.stop()
if not (DATA_PROCESSED / "movies_cleaned.csv").exists():
    st.error("data/processed/movies_cleaned.csv not found. Run preprocessing.ipynb first.")
    st.stop()

model = load_model()
catalog = load_catalog(tuple(int(i) for i in model.item_ids))
has_ensemble = (MODEL_DIR / "ensemble_recommender.joblib").exists()
st.session_state.setdefault("ratings", {})
st.session_state.setdefault("ku_id", int(model.user_index[np.argmax(np.diff(model.seen.indptr))]) if model.seen is not None else int(model.user_index[0]))


# ----------------------------------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
top_n = st.sidebar.slider("Number of recommendations", 5, 20, 10)
beta = st.sidebar.slider("Popularity weight (beta)", 0.0, 8.0, 2.0, 0.25,
                         help="Higher = safer, more popular lists. Lower = more varied lists. 0 = pure personal taste.")
slots = st.sidebar.slider("Slots for new / rare movies", 0, 5, 2,
                          help="Positions at the end of each personalised list kept for the best-predicted movies that have few or no ratings.")
use_ens = st.sidebar.checkbox("Re-rank known users with the ensemble", value=False, disabled=not has_ensemble,
                              help="Random Forest + XGBoost + SVD blend, only for known users. It gave a very small gain in testing.")
st.sidebar.caption(f"Catalogue: {len(model.item_ids):,} movies | known users: {len(model.user_index):,}")


# ----------------------------------------------------------------------------------------- helpers
def status_of(n):
    return "new movie" if n == 0 else ("rare movie" if n < model.warm_min else "")


def show_recs(df):
    if df is None or len(df) == 0:
        st.info("No recommendations for these settings.")
        return
    out = df.merge(catalog[["movieId", "label", "genres"]], on="movieId", how="left")
    st.dataframe(pd.DataFrame({
        "movie": out["label"], "genres": out["genres"], "expected rating": out["expected_rating"],
        "ratings in training": out["n_ratings"], "status": out["n_ratings"].apply(status_of), "source": out["source"],
    }), hide_index=True)


def movie_picker(prefix, label="Search a movie by title", only_new=False):
    query = st.text_input(label, key=f"{prefix}_q")
    pool = np.where(model.n_ratings == 0)[0] if only_new else np.arange(len(model.item_ids))
    if only_new:
        idx = pool[:50]
    elif query.strip():
        mask = np.array([query.strip().lower() in s for s in catalog["label_lower"].values[pool]])
        idx = pool[mask]
        idx = idx[np.argsort(-model.n_ratings[idx])][:50]
    else:
        st.caption("Type part of a title (for example: toy story).")
        return None
    if len(idx) == 0:
        st.caption("No movie matches.")
        return None
    options = {catalog["label"].iloc[i]: int(catalog["movieId"].iloc[i]) for i in idx}
    choice = st.selectbox("Matches", list(options), key=f"{prefix}_sel")
    return options[choice]


def describe_movie(movie_id):
    pos = model.item_pos([movie_id])[0]
    n = int(model.n_ratings[pos])
    st.markdown(f"**{catalog['label'].iloc[pos]}**  \n{catalog['genres'].iloc[pos]}")
    st.caption(f"{n:,} ratings in training" + (f" | {status_of(n)}" if status_of(n) else ""))


def recommend_for(user_id=None, user_ratings=None, genres=None, use_ensemble=False):
    engine = load_ensemble() if use_ensemble else model
    return engine.recommend(user_id=user_id, user_ratings=user_ratings or None, genres=genres or None,
                            top_n=top_n, pop_beta=beta, reserve_new=slots)


# ----------------------------------------------------------------------------------------- layout
st.title("Movie recommender demo")
st.caption("One model for every situation: known user, new user (with or without ratings), known movie, brand-new movie.")
tab_new, tab_known, tab_movie, tab_pred, tab_results = st.tabs(
    ["1. New user (onboarding)", "2. Known user", "3. Movie page", "4. Rating prediction", "5. Results"])


# ----------------------------------------------------------------------------------------- 1. new user
with tab_new:
    left, right = st.columns(2)
    with left:
        st.subheader("Tell us what you like")
        genres_sel = st.multiselect("Genres you like (optional)", model.genre_names, key="onb_genres")
        mid = movie_picker("onb", "Rate a movie you know (search by title)")
        if mid is not None:
            describe_movie(mid)
        rating = st.select_slider("Your rating", options=RATING_VALUES, value=4.0, key="onb_rating")
        b1, b2, b3 = st.columns(3)
        if b1.button("Add rating", key="onb_add") and mid is not None:
            st.session_state.ratings[mid] = rating
        if b2.button("Remove last", key="onb_undo") and st.session_state.ratings:
            st.session_state.ratings.pop(list(st.session_state.ratings)[-1])
        if b3.button("Clear all", key="onb_clear"):
            st.session_state.ratings = {}
        if st.button("Add 5 example ratings (popular movies)", key="onb_example"):
            allowed = model._genre_mask(genres_sel)
            order = np.argsort(-np.where(allowed, model.n_ratings, -1))[:5]
            for pos in order:
                st.session_state.ratings[int(model.item_ids[pos])] = 5.0

        ratings = dict(st.session_state.ratings)
        n = len(ratings)
        st.progress(min(n / ONBOARDING_TARGET, 1.0), text=f"{n} / {ONBOARDING_TARGET} ratings given")
        if ratings:
            labels = catalog.set_index("movieId")["label"]
            st.dataframe(pd.DataFrame({"movie": [labels[m] for m in ratings], "your rating": list(ratings.values())}),
                         hide_index=True)
    with right:
        st.subheader("Your recommendations")
        recs = recommend_for(user_ratings=ratings, genres=genres_sel)
        if n == 0:
            st.caption("No ratings yet: the most popular movies (damped average rating)" + (", filtered by your genres." if genres_sel else "."))
        elif n < ONBOARDING_TARGET:
            st.caption(f"Personalised from {n} rating(s). The more movies you rate, the better it gets (see the Results tab).")
        else:
            st.caption(f"Personalised from {n} ratings.")
        show_recs(recs)


# ----------------------------------------------------------------------------------------- 2. known user
with tab_known:
    def _random_user():
        st.session_state.ku_id = int(np.random.choice(model.user_index))

    st.button("Pick a random user", on_click=_random_user, key="ku_random")
    uid = int(st.number_input("User id", step=1, key="ku_id"))
    pos = model.user_pos([uid])[0]
    if pos < 0:
        st.warning("This user id is not known to the model. Use the onboarding tab for new users.")
    else:
        row = model.seen.indices[model.seen.indptr[pos]:model.seen.indptr[pos + 1]] if model.seen is not None else np.array([], dtype=int)
        left, right = st.columns(2)
        with left:
            st.subheader(f"User {uid}")
            st.caption(f"{len(row):,} movies rated in training")
            if len(row):
                profile = pd.Series(model.G[row].sum(axis=0), index=model.genre_names).sort_values(ascending=False).head(8)
                st.markdown("**Genres of the movies this user rated**")
                st.bar_chart(profile)
        with right:
            st.subheader("Recommendations")
            show_recs(recommend_for(user_id=uid, use_ensemble=use_ens))


# ----------------------------------------------------------------------------------------- 3. movie page
with tab_movie:
    left, right = st.columns(2)
    with left:
        st.subheader("Pick a movie")
        only_new = st.checkbox("Show only brand-new movies (no ratings at all)", key="mv_new")
        movie_id = movie_picker("mv", only_new=only_new)
        alpha = st.slider("Similarity: content (0) <-> user taste (1)", 0.0, 1.0, 0.5, 0.1, key="mv_alpha",
                          help="Content = genres and tags. User taste = what the same users liked. A brand-new movie has no user taste yet.")
        if movie_id is not None:
            describe_movie(movie_id)
    with right:
        st.subheader("Similar movies")
        if movie_id is not None:
            sim = model.similar_movies(movie_id, top_n=top_n, alpha=alpha).merge(catalog[["movieId", "label", "genres"]], on="movieId", how="left")
            st.dataframe(pd.DataFrame({"movie": sim["label"], "genres": sim["genres"], "similarity": sim["similarity"],
                                       "ratings in training": sim["n_ratings"]}), hide_index=True)
            if model.n_ratings[model.item_pos([movie_id])[0]] == 0 and not model.use_content:
                st.caption("Content-based estimation of new movies was switched off during tuning, so a new movie is compared by its content only.")


# ----------------------------------------------------------------------------------------- 4. prediction
with tab_pred:
    st.subheader("Predict one rating")
    left, right = st.columns(2)
    with left:
        mode = st.radio("Who is the user?", [MODE_KNOWN, MODE_SEEDS, MODE_COLD], key="pr_mode")
        pr_user = None
        pr_ratings = None
        if mode == MODE_KNOWN:
            pr_user = int(st.number_input("User id", value=int(st.session_state.ku_id), step=1, key="pr_uid"))
        elif mode == MODE_SEEDS:
            pr_ratings = dict(st.session_state.ratings)
            st.caption(f"{len(pr_ratings)} rating(s) from tab 1" if pr_ratings else "No ratings yet: add some in tab 1 (the prediction falls back to a new user without ratings).")
        pr_movie = movie_picker("pr", "Search the movie")
    with right:
        if pr_movie is not None:
            describe_movie(pr_movie)
            pr_ratings_arg = pr_ratings or None
            uid_arg = pr_user if pr_user is not None else -1
            value = model.predict(uid_arg, pr_movie, user_ratings=pr_ratings_arg)
            st.metric("Predicted rating (hybrid)", f"{value:.2f}")
            st.write("Detected situation:", f"**{model.case_of(uid_arg, pr_movie, pr_ratings_arg)}**")
            if has_ensemble and pr_user is not None:
                st.metric("Predicted rating (ensemble)", f"{load_ensemble().predict(uid_arg, pr_movie):.2f}")

    st.divider()
    st.subheader("The four situations side by side")
    if st.button("Show", key="pr_combos"):
        counts = np.diff(model.seen.indptr) if model.seen is not None else np.ones(len(model.user_index))
        known_user = int(model.user_index[np.argmax(counts)])
        known_movie = int(model.item_ids[np.argmax(model.n_ratings)])
        new_pos = np.where(model.n_ratings == 0)[0]
        rare_pos = np.where((model.n_ratings > 0) & (model.n_ratings < model.warm_min))[0]
        seeds = {int(m): 5.0 for m in model.item_ids[np.argsort(-model.n_ratings)[:3]]}
        movies = [("known movie", known_movie)]
        if len(rare_pos):
            movies.append(("rare movie", int(model.item_ids[rare_pos[0]])))
        if len(new_pos):
            movies.append(("brand-new movie", int(model.item_ids[new_pos[0]])))
        users = [("known user", known_user, None), ("new user, 3 ratings", -1, seeds), ("new user, no ratings", -1, None)]
        table = pd.DataFrame({m_name: {u_name: round(model.predict(u, m, user_ratings=ur), 2) for u_name, u, ur in users}
                              for m_name, m in movies})
        st.dataframe(table)
        st.caption("Rows: who the user is. Columns: what kind of movie. A new user with no ratings gets the same prediction as the movie's average-based estimate; ratings change it.")


# ----------------------------------------------------------------------------------------- 5. results
with tab_results:
    st.subheader("Measured results (test period = the future 20 percent of the ratings)")
    st.caption("RMSE: lower is better. Precision / NDCG / hit rate: higher is better.")
    seg = read_csv_safe("rating_results_by_segment.csv")
    ens_seg = read_csv_safe("ensemble_results_by_segment.csv")
    seeds_df = read_csv_safe("new_user_seed_results.csv")
    topn = read_csv_safe("topn_known_users_with_ensemble.csv")
    if topn is None:
        topn = read_csv_safe("topn_known_users.csv")
    beta_df = read_csv_safe("beta_tradeoff.csv")
    blend = read_csv_safe("ensemble_blend_weights.csv")

    if seeds_df is not None:
        st.markdown("**How many ratings does a new user need?** (RMSE on later ratings, new users of the test period)")
        chart = seeds_df.set_index(seeds_df.columns[0])
        st.line_chart(chart)
    if seg is not None:
        st.markdown("**Rating prediction by situation**")
        st.dataframe(seg, hide_index=True)
    if ens_seg is not None:
        st.markdown("**With the ensemble**")
        st.dataframe(ens_seg, hide_index=True)
    if topn is not None:
        st.markdown("**Top-10 recommendation quality (known users)**")
        st.dataframe(topn.rename(columns={topn.columns[0]: "model"}), hide_index=True)
    if beta_df is not None:
        st.markdown("**Popularity weight (beta): accuracy versus variety** (validation period)")
        st.dataframe(beta_df, hide_index=True)
    if blend is not None:
        st.markdown("**Ensemble blend weights**")
        st.dataframe(blend, hide_index=True)
    settings_path = MODEL_DIR / "chosen_settings.json"
    if settings_path.exists():
        with st.expander("Chosen settings"):
            st.json(json.loads(settings_path.read_text()))
    if all(x is None for x in (seg, ens_seg, seeds_df, topn, beta_df, blend)):
        st.info("No result files found in artifacts/hybrid. Run modeling.ipynb first.")
