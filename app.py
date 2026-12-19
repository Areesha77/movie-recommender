# ============================================================
# CineMatch - Movie Recommendation and User Grouping System  -  Streamlit app
# KNN Collaborative Filtering + K-Means Clustering
#
# How to run on your own laptop:   streamlit run app6.py
# ============================================================

# ---------- 1. Import the libraries ----------
import html                        # makes movie titles safe to show inside HTML
import re                          # used to read the year from a movie title
from concurrent.futures import ThreadPoolExecutor   # loads many posters at the same time
from pathlib import Path           # used to find the artifacts file no matter where the app runs

import joblib                      # loads the saved models and data
import numpy as np
import pandas as pd
import requests                    # used to ask TMDB for movie posters
import streamlit as st
from PIL import Image              # used to make a grey "No poster" picture
from sklearn.metrics.pairwise import cosine_similarity


# ---------- 2. Basic page settings (must be the first Streamlit command) ----------
st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------- 2b. Look and feel (CSS) ----------
st.markdown("""
<style>
.block-container{padding-top:2.2rem;max-width:1500px;}
[data-testid="stToolbar"],footer{display:none !important;}
[data-testid="stImage"] img{border-radius:10px;transition:transform .2s ease,box-shadow .2s ease;}
[data-testid="stImage"] img:hover{transform:scale(1.04);box-shadow:0 8px 24px rgba(0,0,0,.5);}
.brand{color:#e50914;font-weight:900;letter-spacing:.14em;font-size:1.8rem;line-height:2.4rem;}
.who{text-align:center;font-size:2.8rem;font-weight:600;margin:1.2rem 0 2rem;}
.avatar{width:130px;height:130px;border-radius:10px;display:flex;align-items:center;justify-content:center;
font-size:3.6rem;margin:0 auto .6rem auto;color:#ffffff;}
.avatar-name{text-align:center;font-size:1.1rem;opacity:.8;margin-bottom:.5rem;}
.user-chip{display:flex;align-items:center;justify-content:flex-end;gap:10px;font-weight:600;height:2.4rem;}
.mini-avatar{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:6px;font-size:1.2rem;}
.intro{margin:.4rem 0 .8rem;}
.intro-title{font-size:2rem;font-weight:800;line-height:1.2;}
.intro-sub{font-size:1.02rem;opacity:.8;margin-top:.3rem;}
.ai-bar{display:flex;flex-wrap:wrap;gap:8px;margin:.6rem 0 1rem;}
.ai-pill{padding:5px 12px;border-radius:999px;background:rgba(229,9,20,.15);border:1px solid #e50914;
font-size:.85rem;color:#ffffff;}
.row-title{font-size:1.35rem;font-weight:700;margin:1.8rem 0 .6rem;}
.movie-title{font-weight:700;font-size:.95rem;margin-top:.4rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.match{color:#46d369;font-weight:800;font-size:.85rem;margin-right:8px;}
.mine{color:#ffd166;font-weight:800;font-size:.85rem;margin-right:8px;}
.avg{color:#9aa0a6;font-weight:700;font-size:.85rem;margin-right:8px;}
.small-note{font-size:.78rem;opacity:.75;}
.meta-line{font-size:.95rem;margin:.3rem 0 .7rem;opacity:.95;}
@media (max-width:700px){
.who{font-size:1.8rem;}
.intro-title{font-size:1.5rem;}
}
</style>
""", unsafe_allow_html=True)


# ---------- 3. Load the saved models and data (only once) ----------
@st.cache_resource
def load_artifacts():
    artifact_path = Path(__file__).parent / "artifacts" / "movie_recommender_artifacts.joblib"
    return joblib.load(artifact_path)


try:
    art = load_artifacts()
except Exception as error:
    st.error("Could not load artifacts/movie_recommender_artifacts.joblib")
    st.write("Check that the file is inside a folder called 'artifacts' next to app6.py, "
             "and that requirements.txt has the same library versions as the notebook.")
    st.exception(error)
    st.stop()

# Give every saved item the SAME NAME it had in the notebook.
knn_model = art["knn_model"]
kmeans_model = art["kmeans_model"]
train_matrix = art["train_matrix"]
similarity_matrix = art["similarity_matrix"]
user_clusters = art["user_clusters"]
movies = art["movies"]
links = art["links"]
movies_to_rate = art["movies_to_rate"]
movie_average_ratings = art["movie_average_ratings"]
MIN_RATINGS_FOR_NEW_USER = art["min_ratings_for_new_user"]


# ============================================================
# 4. RECOMMENDER FUNCTIONS  (copied from the notebook)
# ============================================================

# ---------- Find the users most similar to an existing user ----------
def get_knn_neighbours(user_id, number_of_neighbours=10):
    if user_id not in similarity_matrix.index:
        return []

    user_vector = similarity_matrix.loc[[user_id]]
    number_to_find = min(number_of_neighbours + 1, len(similarity_matrix))
    distances, indices = knn_model.kneighbors(user_vector, n_neighbors=number_to_find)

    neighbours = []

    for distance, index in zip(distances[0], indices[0]):
        neighbour_id = similarity_matrix.index[index]

        if neighbour_id != user_id:
            similarity = 1 - distance
            neighbours.append((neighbour_id, similarity))

        if len(neighbours) == number_of_neighbours:
            break

    return neighbours


# ---------- Turn similar users into a ranked list of movies ----------
def build_recommendations_from_neighbours(neighbours, already_rated,
                                          number_of_recommendations=10, min_neighbours=2):
    # For every candidate movie we keep:
    # [similarity x rating added up, similarity added up, number of neighbours who rated it]
    movie_scores = {}

    for neighbour_id, similarity in neighbours:
        if similarity <= 0:
            continue

        neighbour_ratings = train_matrix.loc[neighbour_id].dropna()

        for movie_id, rating in neighbour_ratings.items():
            if movie_id in already_rated:
                continue

            if movie_id not in movie_scores:
                movie_scores[movie_id] = [0.0, 0.0, 0]

            movie_scores[movie_id][0] += similarity * rating
            movie_scores[movie_id][1] += similarity
            movie_scores[movie_id][2] += 1

    recommendations = []

    for movie_id, (weighted_sum, weight_total, neighbour_count) in movie_scores.items():
        if neighbour_count >= min_neighbours and weight_total > 0:
            recommendations.append((movie_id, weighted_sum / weight_total, neighbour_count))

    result = pd.DataFrame(recommendations,
                          columns=["movieId", "predicted_rating", "neighbour_count"])

    if result.empty:
        return pd.DataFrame(columns=["movieId", "title", "predicted_rating", "neighbour_count"])

    result = result.merge(movies[["movieId", "title"]], on="movieId")
    result = result.sort_values(["predicted_rating", "neighbour_count"], ascending=[False, False])

    return result.head(number_of_recommendations)[
        ["movieId", "title", "predicted_rating", "neighbour_count"]]


# ---------- Plain KNN recommendations for an existing user ----------
def recommend_knn(user_id, number_of_recommendations=10, number_of_neighbours=10, min_neighbours=2):
    if user_id not in train_matrix.index:
        return pd.DataFrame(columns=["movieId", "title", "predicted_rating", "neighbour_count"])

    already_rated = set(train_matrix.loc[user_id].dropna().index)
    neighbours = get_knn_neighbours(user_id, number_of_neighbours)

    result = build_recommendations_from_neighbours(
        neighbours, already_rated, number_of_recommendations, min_neighbours)

    if result.empty and min_neighbours > 1:
        result = build_recommendations_from_neighbours(
            neighbours, already_rated, number_of_recommendations, 1)

    return result


# ---------- Cluster-assisted recommendations for an existing user ----------
def recommend_within_cluster(user_id, number_of_recommendations=10, number_of_neighbours=10,
                             min_neighbours=2):
    user_cluster_row = user_clusters[user_clusters["userId"] == user_id]

    if user_cluster_row.empty:
        return pd.DataFrame(columns=["movieId", "title", "predicted_rating", "neighbour_count"])

    target_cluster = int(user_cluster_row["cluster"].iloc[0])

    same_cluster_users = user_clusters[user_clusters["cluster"] == target_cluster]["userId"].tolist()
    same_cluster_users = [u for u in same_cluster_users
                          if u != user_id and u in similarity_matrix.index]

    if not same_cluster_users:
        return recommend_knn(user_id, number_of_recommendations, number_of_neighbours, min_neighbours)

    similarities = cosine_similarity(
        similarity_matrix.loc[[user_id]],
        similarity_matrix.loc[same_cluster_users]
    )[0]

    neighbour_scores = sorted(zip(same_cluster_users, similarities),
                              key=lambda item: item[1], reverse=True)
    neighbours = neighbour_scores[:number_of_neighbours]

    already_rated = set(train_matrix.loc[user_id].dropna().index)

    result = build_recommendations_from_neighbours(
        neighbours, already_rated, number_of_recommendations, min_neighbours)

    if result.empty and min_neighbours > 1:
        result = build_recommendations_from_neighbours(
            neighbours, already_rated, number_of_recommendations, 1)

    if result.empty:
        return recommend_knn(user_id, number_of_recommendations, number_of_neighbours, min_neighbours)

    return result


# ---------- NEW USER MODE ----------
# Step 1: turn the new person's ratings {movieId: rating} into a vector
def build_new_user_vector(new_ratings):
    valid_ratings = {}

    for movie_id, rating in new_ratings.items():
        movie_id = int(movie_id)
        rating = float(rating)

        if movie_id in similarity_matrix.columns and 0.5 <= rating <= 5.0:
            valid_ratings[movie_id] = rating

    if len(valid_ratings) < MIN_RATINGS_FOR_NEW_USER:
        raise ValueError(
            f"Please rate at least {MIN_RATINGS_FOR_NEW_USER} movies "
            f"(only {len(valid_ratings)} valid ratings were given).")

    new_user_mean = np.mean(list(valid_ratings.values()))

    new_user_vector = pd.Series(0.0, index=similarity_matrix.columns)

    for movie_id, rating in valid_ratings.items():
        new_user_vector[movie_id] = rating - new_user_mean

    return new_user_vector, new_user_mean, set(valid_ratings.keys())


# Step 2: find which K-Means cluster the new person belongs to
def predict_new_user_cluster(new_ratings):
    new_user_vector, _, _ = build_new_user_vector(new_ratings)
    return int(kmeans_model.predict(new_user_vector.values.reshape(1, -1))[0])


# Fallback: well-rated popular movies (used if every rating is the same)
def popular_movies_fallback(already_rated, number_of_recommendations=10, min_ratings=50):
    popular = movie_average_ratings[movie_average_ratings["rating_count"] >= min_ratings]
    popular = popular[~popular["movieId"].isin(already_rated)]
    popular = popular.merge(movies[["movieId", "title"]], on="movieId")
    popular = popular.sort_values("average_rating", ascending=False)

    result = popular.head(number_of_recommendations).copy()
    result["predicted_rating"] = result["average_rating"]
    result["neighbour_count"] = np.nan

    return result[["movieId", "title", "predicted_rating", "neighbour_count"]]


# Step 3: recommend movies for the new person
def recommend_for_new_user(new_ratings, number_of_recommendations=10, number_of_neighbours=10,
                           min_neighbours=2, method="cluster"):
    new_user_vector, _, already_rated = build_new_user_vector(new_ratings)

    if np.allclose(new_user_vector.values, 0):
        return popular_movies_fallback(already_rated, number_of_recommendations)

    new_user_row = new_user_vector.values.reshape(1, -1)

    def find_result(candidate_users, min_n):
        similarities = cosine_similarity(
            new_user_row, similarity_matrix.loc[candidate_users].values)[0]
        scored = sorted(zip(candidate_users, similarities), key=lambda item: item[1], reverse=True)
        return build_recommendations_from_neighbours(
            scored[:number_of_neighbours], already_rated, number_of_recommendations, min_n)

    all_users = similarity_matrix.index.tolist()

    if method == "cluster":
        cluster_number = predict_new_user_cluster(new_ratings)
        candidate_users = user_clusters[user_clusters["cluster"] == cluster_number]["userId"].tolist()
    else:
        candidate_users = all_users

    result = find_result(candidate_users, min_neighbours)

    if result.empty and min_neighbours > 1:
        result = find_result(candidate_users, 1)
    if result.empty and method == "cluster":
        result = find_result(all_users, min_neighbours)
    if result.empty:
        result = popular_movies_fallback(already_rated, number_of_recommendations)

    return result


# ============================================================
# 5. POSTER FUNCTIONS  (TMDB)
# ============================================================

# Read the TMDB key from Streamlit secrets. If there is no key, the app still works (no posters).
try:
    TMDB_API_KEY = st.secrets["TMDB_API_KEY"]
except Exception:
    TMDB_API_KEY = None


# Make a plain grey picture to show when a movie has no poster
def make_placeholder():
    return Image.new("RGB", (300, 450), color=(60, 60, 60))


# ============================================================
# 5a. GENRES
# ============================================================

genre_lookup = dict(zip(movies["movieId"], movies["genres"]))

all_genres = sorted({genre
                     for text in movies["genres"].dropna()
                     for genre in str(text).split("|")
                     if genre and genre != "(no genres listed)"})


# ============================================================
# 5a2. CLUSTER INSIGHTS (shown on the About tab)
# ============================================================

def show_cluster_insights():
    st.subheader("How K-Means grouped the users")
    st.caption("Users in the same group rate movies in a similar way. "
               "This is what 'Cluster-assisted KNN' uses to narrow down the search.")

    group_sizes = user_clusters["cluster"].value_counts().sort_index()
    size_table = pd.DataFrame({"Users": group_sizes.values},
                              index=[f"Group {group}" for group in group_sizes.index])
    st.bar_chart(size_table)

    chosen_group = st.selectbox("Look inside a group", group_sizes.index.tolist(),
                                format_func=lambda group: f"Group {group}")

    group_users = [user for user in user_clusters[user_clusters["cluster"] == chosen_group]["userId"]
                   if user in train_matrix.index]
    group_ratings = train_matrix.loc[group_users]

    rating_counts = group_ratings.notna().sum()
    rating_averages = group_ratings.mean()

    st.write(f"**Group {chosen_group}** has **{len(group_users)} users**.")

    left, right = st.columns(2)

    with left:
        st.markdown("**Favourite movies of this group**")
        min_votes = 5 if len(group_users) >= 25 else 2
        favourites = pd.DataFrame({"movieId": rating_counts.index,
                                   "Average rating": rating_averages.values,
                                   "Ratings": rating_counts.values})
        favourites = favourites[favourites["Ratings"] >= min_votes]
        favourites = favourites.sort_values(["Average rating", "Ratings"], ascending=[False, False]).head(10)
        favourites = favourites.merge(movies[["movieId", "title"]], on="movieId")
        favourites["Average rating"] = favourites["Average rating"].round(2)

        if favourites.empty:
            st.write("Not enough ratings in this group to show favourites.")
        else:
            st.dataframe(favourites[["title", "Average rating", "Ratings"]].rename(columns={"title": "Title"}),
                         hide_index=True, use_container_width=True)

    with right:
        st.markdown("**Most-rated genres in this group**")
        genre_totals = {}
        for movie_id, count in rating_counts.items():
            if count == 0:
                continue
            for genre in genres_of(movie_id).split("|"):
                if genre and genre != "(no genres listed)":
                    genre_totals[genre] = genre_totals.get(genre, 0) + int(count)

        if genre_totals:
            top_genres = pd.Series(genre_totals).sort_values(ascending=False).head(8)
            st.bar_chart(pd.DataFrame({"Ratings": top_genres}))
        else:
            st.write("No genre information for this group.")


# ============================================================
# 5b. MORE TMDB FUNCTIONS  (fast poster rows + movie details)
# ============================================================

tmdb_lookup = dict(zip(links["movieId"], links["tmdbId"]))


# Ask TMDB for ONE poster path. This function does not use Streamlit, so it is safe to run in threads.
def _fetch_poster_path(tmdb_id):
    try:
        response = requests.get(f"https://api.themoviedb.org/3/movie/{tmdb_id}",
                                params={"api_key": TMDB_API_KEY}, timeout=5)
        return response.json().get("poster_path") if response.ok else None
    except Exception:
        return None


# Get the posters for a whole row at the same time
@st.cache_data(ttl=3600, show_spinner=False)
def get_poster_map(movie_ids):
    result = {movie_id: None for movie_id in movie_ids}
    if not TMDB_API_KEY:
        return result

    jobs = {}
    for movie_id in movie_ids:
        tmdb_id = tmdb_lookup.get(movie_id)
        if tmdb_id is not None and not pd.isna(tmdb_id):
            jobs[movie_id] = int(tmdb_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {movie_id: pool.submit(_fetch_poster_path, tmdb_id) for movie_id, tmdb_id in jobs.items()}
        for movie_id, future in futures.items():
            path = future.result()
            result[movie_id] = f"https://image.tmdb.org/t/p/w500{path}" if path else None

    return result


# Details for the popup: story, year, length, cast, trailer, big picture
@st.cache_data(ttl=3600, show_spinner=False)
def get_movie_details(movie_id):
    details = {"overview": None, "year": None, "runtime": None, "tagline": None,
               "cast": [], "trailer": None, "backdrop": None, "poster": None}

    tmdb_id = tmdb_lookup.get(movie_id)
    if not TMDB_API_KEY or tmdb_id is None or pd.isna(tmdb_id):
        return details

    try:
        response = requests.get(f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}",
                                params={"api_key": TMDB_API_KEY, "append_to_response": "credits,videos"},
                                timeout=6)
        if not response.ok:
            return details
        data = response.json()
    except Exception:
        return details

    details["overview"] = data.get("overview") or None
    details["tagline"] = data.get("tagline") or None
    details["runtime"] = data.get("runtime") or None
    if data.get("release_date"):
        details["year"] = data["release_date"][:4]
    if data.get("backdrop_path"):
        details["backdrop"] = f"https://image.tmdb.org/t/p/w1280{data['backdrop_path']}"
    if data.get("poster_path"):
        details["poster"] = f"https://image.tmdb.org/t/p/w500{data['poster_path']}"

    details["cast"] = [person["name"] for person in data.get("credits", {}).get("cast", [])[:6]
                       if person.get("name")]

    videos = [video for video in data.get("videos", {}).get("results", [])
              if video.get("site") == "YouTube" and video.get("key")]
    trailers = [video for video in videos if video.get("type") == "Trailer"] or videos
    trailers.sort(key=lambda video: bool(video.get("official")), reverse=True)
    if trailers:
        details["trailer"] = f"https://www.youtube.com/watch?v={trailers[0]['key']}"

    return details


# ============================================================
# 5c. MOVIE FACTS AND "MORE LIKE THIS"
# ============================================================

title_lookup_all = dict(zip(movies["movieId"], movies["title"]))
avg_lookup = dict(zip(movie_average_ratings["movieId"], movie_average_ratings["average_rating"]))
count_lookup = dict(zip(movie_average_ratings["movieId"], movie_average_ratings["rating_count"]))


def movie_title(movie_id):
    return str(title_lookup_all.get(int(movie_id), "Unknown title"))


def year_from_title(title):
    found = re.search(r"\((\d{4})\)\s*$", title)
    return found.group(1) if found else None


def genres_of(movie_id):
    return str(genre_lookup.get(int(movie_id), ""))


def short_genres(movie_id, how_many=2):
    names = [g for g in genres_of(movie_id).split("|") if g and g != "(no genres listed)"]
    return " · ".join(names[:how_many])


# Popular, well-rated movies (used to fill genre rows and the "rate these" row)
_qualifying = movie_average_ratings[(movie_average_ratings["rating_count"] >= 50)
                                    & (movie_average_ratings["average_rating"] >= 3.5)]
if len(_qualifying) < 30:
    _qualifying = movie_average_ratings[movie_average_ratings["rating_count"]
                                        >= movie_average_ratings["rating_count"].median()]
popular_pool = _qualifying.sort_values("rating_count", ascending=False)["movieId"].astype(int).tolist()

_min_votes_for_similar = min(10, int(movie_average_ratings["rating_count"].median()))


# Movie-to-movie similarity from the same rating table the KNN model uses
@st.cache_resource
def get_item_matrix():
    matrix = similarity_matrix.values.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0] = 1.0
    positions = {int(movie_id): index for index, movie_id in enumerate(similarity_matrix.columns)}
    return matrix, norms, positions


def similar_movies(movie_id, how_many=12, exclude=()):
    matrix, norms, positions = get_item_matrix()
    movie_id = int(movie_id)
    if movie_id not in positions:
        return []

    index = positions[movie_id]
    scores = (matrix.T @ matrix[:, index]) / (norms * norms[index])
    scores[index] = -1.0

    column_ids = similarity_matrix.columns
    result = []
    for position in np.argsort(-scores):
        candidate = int(column_ids[position])
        if candidate in exclude or candidate == movie_id:
            continue
        if count_lookup.get(candidate, 0) < _min_votes_for_similar:
            continue
        result.append(candidate)
        if len(result) == how_many:
            break
    return result


# ============================================================
# 5d. PROFILES, RATINGS AND MY LIST  (kept in the browser session)
# ============================================================

ROW_SIZE = 6
NUMBER_OF_NEIGHBOURS = 10
PRESET_NAMES = ["Areesha", "Mehreen", "Laiba"]      # the three fixed profiles
AVATARS = [("😎", "#e50914"), ("😊", "#1f6feb"), ("🤓", "#2ea043"), ("🦊", "#f0883e"),
           ("🐼", "#8957e5"), ("🎧", "#d4a017"), ("🌟", "#db61a2")]


# Pick preset MovieLens users with different tastes.
# Step 1: the most active user of each K-Means group (biggest groups first).
# Step 2: if there are fewer groups than profiles, fill the rest with active users whose
#         taste is the LEAST similar to the users already chosen.
@st.cache_resource
def get_preset_user_ids():
    counts = train_matrix.notna().sum(axis=1)
    cluster_of = dict(zip(user_clusters["userId"], user_clusters["cluster"]))

    best = {}
    for user_id, number in counts.items():
        cluster = cluster_of.get(user_id)
        if cluster is None:
            continue
        if cluster not in best or number > counts[best[cluster]]:
            best[cluster] = user_id
    order = user_clusters["cluster"].value_counts().index.tolist()
    chosen = [int(best[cluster]) for cluster in order if cluster in best][:len(PRESET_NAMES)]

    if len(chosen) < len(PRESET_NAMES):
        pool = [u for u in counts.sort_values(ascending=False).index[:100]
                if int(u) not in chosen and u in similarity_matrix.index]
        while len(chosen) < len(PRESET_NAMES) and pool:
            sims = cosine_similarity(similarity_matrix.loc[pool],
                                     similarity_matrix.loc[chosen]).mean(axis=1)
            pick = pool[int(np.argmin(sims))]
            chosen.append(int(pick))
            pool.remove(pick)

    return chosen


def make_profile(name, kind, avatar_index, user_id=None, ratings=None):
    # "ratings"    = the ratings the profile started with (sign-up ratings for new profiles)
    # "my_ratings" = ratings given inside the app while using it
    return {"name": name, "kind": kind, "user_id": user_id, "ratings": ratings or {},
            "my_ratings": {}, "my_list": [], "avatar": avatar_index % len(AVATARS)}


def init_state():
    if "profiles" not in st.session_state:
        profiles = {}
        for index, user_id in enumerate(get_preset_user_ids()):
            profiles[f"user_{user_id}"] = make_profile(PRESET_NAMES[index % len(PRESET_NAMES)],
                                                       "existing", index, user_id=user_id)
        st.session_state["profiles"] = profiles
        st.session_state["active_profile"] = None
        st.session_state["screen"] = "pick"
        st.session_state["guest_counter"] = 0


def active_profile():
    return st.session_state["profiles"][st.session_state["active_profile"]]


# ----- button actions (callbacks) -----
def choose_profile(key):
    st.session_state["active_profile"] = key
    st.session_state["screen"] = "home"


def switch_profile():
    st.session_state["active_profile"] = None
    st.session_state["screen"] = "pick"


def go_to_add_profile():
    st.session_state["screen"] = "add"


def go_to_picker():
    st.session_state["screen"] = "pick"


def request_open(movie_id, play=False):
    st.session_state["open_movie"] = (int(movie_id), play)


def toggle_my_list(movie_id):
    profile = active_profile()
    movie_id = int(movie_id)
    if movie_id in profile["my_list"]:
        profile["my_list"].remove(movie_id)
    else:
        profile["my_list"].append(movie_id)


def save_rating(movie_id, value):
    active_profile()["my_ratings"][int(movie_id)] = float(value)


def remove_rating(movie_id):
    active_profile()["my_ratings"].pop(int(movie_id), None)


def reset_ratings():
    active_profile()["my_ratings"].clear()


# ----- what this profile has rated -----
def base_ratings(profile):
    if profile["kind"] == "existing":
        row = train_matrix.loc[profile["user_id"]].dropna()
        return {int(movie_id): float(rating) for movie_id, rating in row.items()}
    return {int(movie_id): float(rating) for movie_id, rating in profile["ratings"].items()}


# Starting ratings + ratings given in the app (the new ones win)
def effective_ratings(profile):
    ratings = base_ratings(profile)
    for movie_id, rating in profile["my_ratings"].items():
        ratings[int(movie_id)] = float(rating)
    return ratings


# Recommendations for a profile (remembered, so the page stays fast)
@st.cache_data(show_spinner=False)
def cached_recommendations(kind, user_id, ratings_items, method, min_neighbours, how_many):
    # A MovieLens user who has not rated anything new: use the original functions
    if kind == "existing" and not ratings_items:
        if method == "cluster":
            return recommend_within_cluster(user_id, how_many, NUMBER_OF_NEIGHBOURS, min_neighbours)
        return recommend_knn(user_id, how_many, NUMBER_OF_NEIGHBOURS, min_neighbours)
    # Everyone else: treat the ratings like a "new user"
    return recommend_for_new_user(dict(ratings_items), how_many, NUMBER_OF_NEIGHBOURS,
                                  min_neighbours, method)


def get_profile_recommendations(profile, method, min_neighbours, how_many=60):
    if profile["kind"] == "existing" and not profile["my_ratings"]:
        ratings_items = ()
    else:
        ratings_items = tuple(sorted(effective_ratings(profile).items()))
    return cached_recommendations(profile["kind"], profile["user_id"], ratings_items,
                                  method, min_neighbours, how_many)


# Which K-Means group is this profile in?
def get_profile_cluster(profile, ratings):
    try:
        if profile["kind"] == "existing":
            row = user_clusters[user_clusters["userId"] == profile["user_id"]]
            return int(row["cluster"].iloc[0]) if not row.empty else None
        return predict_new_user_cluster(ratings)
    except Exception:
        return None


def stars(value):
    return f"{float(value):.1f} ★"


# ============================================================
# 5e. SMALL BUILDING BLOCKS OF THE SCREEN
# ============================================================

# Returns (badge html, small note under it) for one movie
def movie_badge(movie_id):
    movie_id = int(movie_id)
    mine = st.session_state.get("ratings_now", {}).get(movie_id)
    if mine is not None:
        return f'<span class="mine">You rated {stars(mine)}</span>', ""

    prediction = st.session_state.get("pred_map", {}).get(movie_id)
    if prediction is not None and not pd.isna(prediction[1]):
        predicted, count = prediction
        word = "user" if int(count) == 1 else "users"
        return (f'<span class="match">Predicted {stars(predicted)}</span>',
                f"based on {int(count)} similar {word}")

    average = avg_lookup.get(movie_id)
    if average is not None and not pd.isna(average):
        return f'<span class="avg">Avg {stars(average)}</span>', ""
    return "", ""


def show_footer():
    st.markdown("---")
    st.caption("Built with the MovieLens dataset. "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")


# One movie card: poster, title, rating info, and two small buttons
def render_card(movie_id, poster_url, key):
    profile = active_profile()
    title = html.escape(movie_title(movie_id))
    badge, note = movie_badge(movie_id)

    st.image(poster_url if poster_url else make_placeholder())
    st.markdown(f'<div class="movie-title" title="{title}">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'{badge}<span class="small-note">{html.escape(short_genres(movie_id))}</span>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="small-note">{note or "&nbsp;"}</div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="small")
    left.button("⭐ Rate", key=f"info_{key}", help="Rate this movie and see details", width="stretch",
                on_click=request_open, args=(movie_id,))
    in_list = int(movie_id) in profile["my_list"]
    right.button("✓" if in_list else "＋", key=f"list_{key}", width="stretch",
                 help="Remove from My List" if in_list else "Add to My List",
                 on_click=toggle_my_list, args=(movie_id,))


# A grid of cards, ROW_SIZE per line
def render_grid(movie_ids, key_prefix):
    movie_ids = [int(movie_id) for movie_id in movie_ids]
    for start in range(0, len(movie_ids), ROW_SIZE):
        chunk = movie_ids[start:start + ROW_SIZE]
        posters = get_poster_map(tuple(chunk))
        for column, movie_id in zip(st.columns(ROW_SIZE), chunk):
            with column:
                render_card(movie_id, posters.get(movie_id), f"{key_prefix}_{movie_id}")


def render_row(row_title, movie_ids, key_prefix):
    st.markdown(f'<div class="row-title">{html.escape(row_title)}</div>', unsafe_allow_html=True)
    render_grid(movie_ids, key_prefix)


# ============================================================
# 5f. THE MOVIE POPUP  (rate it, details, list, more like this)
# ============================================================

def show_movie_dialog(movie_id, play_trailer=False):
    title = movie_title(movie_id)

    def body():
        profile = active_profile()
        details = get_movie_details(movie_id)
        ratings_now = st.session_state.get("ratings_now", {})

        # Big picture
        if details["backdrop"] or details["poster"]:
            st.image(details["backdrop"] or details["poster"])
        else:
            st.image(make_placeholder())

        # Line with year, length, genres, average rating
        parts = []
        year = details["year"] or year_from_title(title)
        if year:
            parts.append(html.escape(str(year)))
        if details["runtime"]:
            parts.append(f'{details["runtime"] // 60}h {details["runtime"] % 60}m')
        if short_genres(movie_id, 3):
            parts.append(html.escape(short_genres(movie_id, 3)))
        average = avg_lookup.get(movie_id)
        if average is not None and not pd.isna(average):
            parts.append(f"Average rating {stars(average)}")
        st.markdown('<div class="meta-line">' + " · ".join(parts) + "</div>", unsafe_allow_html=True)

        # What the model predicts for this person
        prediction = st.session_state.get("pred_map", {}).get(movie_id)
        if prediction is not None and not pd.isna(prediction[1]):
            st.markdown(f'<span class="match">Predicted for you: {stars(prediction[0])}</span>'
                        f'<span class="small-note">based on {int(prediction[1])} similar users</span>',
                        unsafe_allow_html=True)

        if details["tagline"]:
            st.markdown(f'*{details["tagline"]}*')
        st.write(details["overview"] or "No description is available for this movie yet.")
        if details["cast"]:
            st.markdown(f'**Cast:** {", ".join(details["cast"])}')

        # ----- Rating -----
        st.markdown("---")
        st.markdown("**⭐ Rate this movie**")
        current = ratings_now.get(movie_id)
        rating_value = st.slider("Your rating (0.5 to 5)", 0.5, 5.0,
                                 float(current) if current is not None else 3.0, 0.5,
                                 key=f"dlg_rate_{movie_id}")
        if current is not None:
            st.caption(f"Your current rating: {stars(current)}")

        in_list = movie_id in profile["my_list"]
        has_own_rating = movie_id in profile["my_ratings"]
        c1, c2, c3, _ = st.columns([1.4, 1.4, 1.6, 2])

        if c1.button("Save rating", key=f"dlg_save_{movie_id}", type="primary", width="stretch"):
            save_rating(movie_id, rating_value)
            st.session_state["toast"] = f"Saved {stars(rating_value)}. Your picks are being updated."
            st.rerun()
        if has_own_rating and c2.button("Remove rating", key=f"dlg_remove_{movie_id}", width="stretch"):
            remove_rating(movie_id)
            st.session_state["toast"] = "Rating removed. Your picks are being updated."
            st.rerun()
        if c3.button("✓ In My List" if in_list else "＋ My List", key=f"dlg_list_{movie_id}",
                     width="stretch"):
            toggle_my_list(movie_id)
            st.session_state["toast"] = "Removed from My List." if in_list else "Added to My List."
            st.rerun()

        # Trailer (optional, kept out of the way)
        if details["trailer"]:
            with st.expander("Watch trailer", expanded=play_trailer):
                st.video(details["trailer"])

        # More like this
        rated = set(ratings_now.keys())
        more = similar_movies(movie_id, 5, exclude=rated)
        if more:
            st.markdown('<div class="row-title" style="font-size:1.1rem">More like this</div>',
                        unsafe_allow_html=True)
            posters = get_poster_map(tuple(more))
            for column, other_id in zip(st.columns(5), more):
                with column:
                    st.image(posters.get(other_id) or make_placeholder())
                    short_title = html.escape(movie_title(other_id))
                    st.markdown(f'<div class="movie-title" title="{short_title}">{short_title}</div>',
                                unsafe_allow_html=True)
                    if st.button("Open", key=f"dlg_more_{movie_id}_{other_id}", width="stretch"):
                        request_open(other_id)
                        st.rerun()

    st.dialog(title, width="large")(body)()


# ============================================================
# 5g. THE "WHO'S WATCHING?" SCREENS
# ============================================================

def avatar_html(avatar_index, symbol=None):
    emoji, color = AVATARS[avatar_index % len(AVATARS)]
    return f'<div class="avatar" style="background:{color};">{symbol or emoji}</div>'


def show_profile_picker():
    st.markdown('<div class="brand" style="text-align:center;">CINEMATCH</div>', unsafe_allow_html=True)
    st.markdown('<div class="who">Who\'s watching?</div>', unsafe_allow_html=True)

    profile_keys = list(st.session_state["profiles"].keys()) + ["__add__"]

    for start in range(0, len(profile_keys), 6):
        for column, key in zip(st.columns(6), profile_keys[start:start + 6]):
            with column:
                if key == "__add__":
                    st.markdown('<div class="avatar" style="background:#333;">＋</div>'
                                '<div class="avatar-name">Add profile</div>', unsafe_allow_html=True)
                    st.button("Add profile", key="pick_add", width="stretch", on_click=go_to_add_profile)
                else:
                    profile = st.session_state["profiles"][key]
                    st.markdown(avatar_html(profile["avatar"]) +
                                f'<div class="avatar-name">{html.escape(profile["name"])}</div>',
                               unsafe_allow_html=True)
                    st.button("Watch", key=f"pick_{key}", width="stretch",
                              on_click=choose_profile, args=(key,))

    st.write("")
    with st.expander("Advanced: sign in with a MovieLens user ID"):
        all_user_ids = sorted(train_matrix.index.tolist())
        chosen_user = st.number_input("MovieLens user ID", min_value=int(min(all_user_ids)),
                                      max_value=int(max(all_user_ids)), value=int(all_user_ids[0]),
                                      step=1, key="advanced_user_id")
        if st.button("Watch as this user", key="advanced_go"):
            key = f"user_{int(chosen_user)}"
            if key not in st.session_state["profiles"]:
                st.session_state["profiles"][key] = make_profile(
                    f"User {int(chosen_user)}", "existing", len(st.session_state["profiles"]),
                    user_id=int(chosen_user))
            choose_profile(key)
            st.rerun()

    show_footer()


def show_add_profile():
    st.markdown('<div class="brand" style="text-align:center;">CINEMATCH</div>', unsafe_allow_html=True)
    st.markdown('<div class="who" style="font-size:2.2rem;">Create your profile</div>', unsafe_allow_html=True)

    name = st.text_input("Profile name", value="", placeholder="Your name", max_chars=14)
    st.caption("This profile is temporary. It disappears when you close or refresh this page.")

    st.write(f"Pick at least {MIN_RATINGS_FOR_NEW_USER} movies you have watched and rate them. "
             "Use different ratings, so we can learn what you like.")

    title_lookup = dict(zip(movies_to_rate["movieId"], movies_to_rate["title"]))
    chosen_ids = st.multiselect("Search and select movies you have seen",
                                options=list(title_lookup.keys()),
                                format_func=lambda movie_id: title_lookup[movie_id])

    st.progress(min(len(chosen_ids) / MIN_RATINGS_FOR_NEW_USER, 1.0),
                text=f"{len(chosen_ids)} of {MIN_RATINGS_FOR_NEW_USER} movies chosen")

    new_ratings = {}
    for movie_id in chosen_ids:
        new_ratings[int(movie_id)] = st.slider(title_lookup[movie_id], 0.5, 5.0, 3.0, 0.5,
                                               key=f"rating_{movie_id}")

    create_col, cancel_col, _ = st.columns([1.3, 1, 6])
    cancel_col.button("Cancel", key="add_cancel", width="stretch", on_click=go_to_picker)

    if create_col.button("Create profile", key="add_create", type="primary", width="stretch"):
        try:
            build_new_user_vector(new_ratings)      # raises ValueError if there are too few ratings
        except ValueError as error:
            st.warning(str(error))
        else:
            st.session_state["guest_counter"] += 1
            key = f"guest_{st.session_state['guest_counter']}"
            st.session_state["profiles"][key] = make_profile(
                name.strip() or f"Guest {st.session_state['guest_counter']}", "new",
                len(st.session_state["profiles"]), ratings=new_ratings)
            choose_profile(key)
            st.rerun()

    show_footer()


# ============================================================
# 5h. THE HOME SCREEN
# ============================================================

GENRE_ROWS = [("Action & Adventure", ["Action", "Adventure"]),
              ("Comedies", ["Comedy"]),
              ("Dramas", ["Drama"]),
              ("Sci-Fi & Fantasy", ["Sci-Fi", "Fantasy"]),
              ("Thrillers", ["Thriller"]),
              ("Romance", ["Romance"])]


# Decide which movies go in which row (no movie shows up twice)
def build_home_rows(profile, recs, rated):
    used = set()

    def take(candidates, how_many=ROW_SIZE):
        picked = []
        for movie_id in candidates:
            movie_id = int(movie_id)
            if movie_id in used or movie_id in rated:
                continue
            picked.append(movie_id)
            used.add(movie_id)
            if len(picked) == how_many:
                break
        return picked

    rec_ids = recs["movieId"].astype(int).tolist() if not recs.empty else []

    rows = [("Recommended for you", take(rec_ids, ROW_SIZE * 2))]

    # "Because you watched ..." uses a movie this person rated highly
    _, _, positions = get_item_matrix()
    ratings = effective_ratings(profile)
    good = [(rating, count_lookup.get(movie_id, 0), movie_id)
            for movie_id, rating in ratings.items() if rating >= 4.0 and movie_id in positions]
    if good:
        anchor = max(good)[2]
        rows.append((f"Because you rated {movie_title(anchor)} highly",
                     take(similar_movies(anchor, 30, exclude=rated))))

    rows.append(("Popular movies - rate the ones you know", take(popular_pool)))

    for row_title, wanted in GENRE_ROWS:
        wanted_set = set(wanted)
        candidates = [movie_id for movie_id in rec_ids + popular_pool
                      if wanted_set & set(genres_of(movie_id).split("|"))]
        rows.append((row_title, take(candidates)))

    return [(title, ids) for title, ids in rows if len(ids) >= 3]


# The AI explanation bar: group, method, neighbours
def show_ai_bar(profile, ratings, method_label, min_neighbours):
    group = get_profile_cluster(profile, ratings)
    group_text = f"Group {group}" if group is not None else "Group unknown"
    pills = [f"🧠 You're in {group_text}",
             f"Method: {method_label}",
             f"Neighbours: {NUMBER_OF_NEIGHBOURS}",
             f"Min. neighbours per movie: {min_neighbours}",
             f"Ratings used: {len(ratings)}"]
    st.markdown('<div class="ai-bar">' +
                "".join(f'<span class="ai-pill">{html.escape(text)}</span>' for text in pills) +
                '</div>', unsafe_allow_html=True)


def show_home(profile, recs, ratings, method_label, min_neighbours):
    st.markdown('<div class="intro"><div class="intro-title">Rate movies to improve your picks</div>'
                '<div class="intro-sub">Press ⭐ Rate on any movie and give it 0.5 to 5 stars. '
                'Your recommendations update straight away.</div></div>', unsafe_allow_html=True)
    show_ai_bar(profile, ratings, method_label, min_neighbours)

    rows = build_home_rows(profile, recs, set(ratings.keys()))

    for index, (row_title, movie_ids) in enumerate(rows):
        render_row(row_title, movie_ids, f"home{index}")


def show_search():
    query = st.text_input("Search", placeholder="🔍  Search for a movie title", key="search_box",
                          label_visibility="collapsed")
    chosen_genres = st.multiselect("Browse by genre", all_genres, key="search_genres")

    if query.strip():
        matches = movies[movies["title"].str.contains(query.strip(), case=False, regex=False)]
        found = matches["movieId"].astype(int).head(24).tolist()
        if not found:
            st.info("No movies found. Try a different title.")
            return
    elif chosen_genres:
        wanted = set(chosen_genres)
        found = [movie_id for movie_id in popular_pool
                 if wanted & set(genres_of(movie_id).split("|"))][:24]
        if not found:
            st.info("No popular movies found for those genres.")
            return
    else:
        st.caption("Type a title above, or pick a genre to browse.")
        return

    render_grid(found, "search")


def show_my_ratings(profile, recs, ratings):
    mine = profile["my_ratings"]
    base = base_ratings(profile)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rated in this session", len(mine))
    c2.metric("Total ratings used", len(ratings))
    average = float(np.mean(list(ratings.values()))) if ratings else 0.0
    c3.metric("Your average rating", stars(average))

    # Rate -> recommendations change: show the current top picks
    st.markdown('<div class="row-title">Your top picks right now</div>', unsafe_allow_html=True)
    if recs.empty:
        st.info("No recommendations yet. Rate a few movies to get started.")
    else:
        top = recs.head(5).copy()
        top["Genres"] = top["movieId"].apply(genres_of)
        top["Predicted rating"] = top["predicted_rating"].round(2)
        top["Similar users"] = top["neighbour_count"]
        st.dataframe(top[["title", "Genres", "Predicted rating", "Similar users"]]
                     .rename(columns={"title": "Title"}),
                     hide_index=True, use_container_width=True)
        st.caption("Rate more movies and watch this list change.")

    st.markdown('<div class="row-title">Rated by you in CineMatch</div>', unsafe_allow_html=True)
    if mine:
        render_grid(list(mine.keys())[::-1], "myrat")
    else:
        st.info("You have not rated any movie here yet. Press ⭐ Rate on a movie to start.")

    with st.expander("All ratings used for your recommendations"):
        rows = []
        for movie_id, rating in ratings.items():
            if movie_id in mine:
                source = "Rated in CineMatch"
            elif profile["kind"] == "existing":
                source = "MovieLens history"
            else:
                source = "Sign-up ratings"
            rows.append({"Title": movie_title(movie_id), "Rating": rating, "Source": source})
        if rows:
            table = pd.DataFrame(rows).sort_values(["Rating", "Title"], ascending=[False, True])
            st.dataframe(table, hide_index=True, use_container_width=True)
        else:
            st.write("No ratings yet.")


def show_my_list(profile):
    if not profile["my_list"]:
        st.info("Your list is empty. Press ＋ on any movie to save it here.")
        return
    render_grid(profile["my_list"], "mylist")


def show_about(profile, recs):
    st.subheader("About CineMatch")
    st.write("CineMatch suggests movies by learning from people with a taste like yours. "
             "It is a university AI lab project built on the MovieLens dataset.")

    with st.expander("How the recommendations work"):
        st.markdown(
            "1. **You rate movies.** Every star rating tells the system what you like.\n"
            "2. **Find your taste twins.** We compare your ratings with hundreds of MovieLens users (KNN).\n"
            "3. **Find your group.** K-Means puts you in a group of users with a similar taste (a cluster).\n"
            "4. **Recommend.** We look at what similar users rated highly that you have not seen yet, "
            "and rank those movies by the **predicted rating** we expect you to give. "
            "The number of similar users who rated the movie is shown under it.\n\n"
            "Every rating you save is added to your profile, so your picks change as you rate."
        )

    with st.expander("Under the hood: user groups (K-Means)"):
        show_cluster_insights()

    if not recs.empty:
        table = recs.copy()
        table["genres"] = table["movieId"].apply(genres_of)
        table["predicted_rating"] = table["predicted_rating"].round(2)
        table = table[["title", "genres", "predicted_rating", "neighbour_count"]]
        table.columns = ["Title", "Genres", "Predicted rating", "Similar users who rated it"]
        st.download_button("⬇️ Download my recommendations (CSV)",
                           table.to_csv(index=False).encode("utf-8"),
                           file_name="my_movie_recommendations.csv", mime="text/csv")


# ============================================================
# 6. THE APP
# ============================================================

init_state()

if "toast" in st.session_state:
    st.toast(st.session_state.pop("toast"))

# ----- Not signed in yet: show the profile screens -----
if st.session_state["active_profile"] is None:
    if st.session_state["screen"] == "add":
        show_add_profile()
    else:
        show_profile_picker()
    st.stop()

profile = active_profile()

# ----- Advanced settings (hidden in the sidebar) -----
with st.sidebar:
    st.header("⚙️ Advanced")
    method_label = st.radio("Method", ["Cluster-assisted KNN", "Plain KNN"],
                            help="Cluster-assisted KNN only looks for neighbours inside your user group. "
                                 "Plain KNN looks at all users.")
    method = "cluster" if method_label == "Cluster-assisted KNN" else "knn"
    min_neighbours = st.slider("Minimum neighbours who rated a movie", 1, 5,
                               int(art["min_neighbours_default"]),
                               help="A movie is only recommended if at least this many similar users rated it.")
    st.button("Reset my ratings", key="reset_ratings", on_click=reset_ratings,
              help="Removes the ratings you gave inside CineMatch")

# ----- Top bar -----
brand_col, user_col, switch_col = st.columns([6, 2, 2])
brand_col.markdown('<div class="brand">CINEMATCH</div>', unsafe_allow_html=True)
emoji, color = AVATARS[profile["avatar"]]
user_col.markdown(f'<div class="user-chip"><span class="mini-avatar" style="background:{color};">{emoji}</span>'
                  f'{html.escape(profile["name"])}</div>', unsafe_allow_html=True)
switch_col.button("Switch profile", key="switch_profile", width="stretch", on_click=switch_profile)

# ----- Work out the ratings and recommendations for this profile -----
ratings_now = effective_ratings(profile)
st.session_state["ratings_now"] = ratings_now

with st.spinner("Finding movies you will love..."):
    recs = get_profile_recommendations(profile, method, min_neighbours)

st.session_state["pred_map"] = {int(row.movieId): (float(row.predicted_rating), row.neighbour_count)
                                for row in recs.itertuples()}

tab_home, tab_search, tab_ratings, tab_list, tab_about = st.tabs(
    ["🏠 Home", "🔍 Search", "⭐ My Ratings", "📋 My List", "ℹ️ About"])

with tab_home:
    show_home(profile, recs, ratings_now, method_label, min_neighbours)
with tab_search:
    show_search()
with tab_ratings:
    show_my_ratings(profile, recs, ratings_now)
with tab_list:
    show_my_list(profile)
with tab_about:
    show_about(profile, recs)

show_footer()

# ----- Open the movie popup if a card asked for it -----
if "open_movie" in st.session_state:
    popup_movie_id, popup_play = st.session_state.pop("open_movie")
    show_movie_dialog(popup_movie_id, popup_play)
