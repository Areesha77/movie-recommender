# ============================================================
# Movie Recommendation and User Grouping System  -  Streamlit app
# KNN Collaborative Filtering + K-Means Clustering
#
# How to run on your own laptop:   streamlit run app.py
# ============================================================

# ---------- 1. Import the libraries ----------
from pathlib import Path           # used to find the artifacts file no matter where the app runs

import joblib                      # loads the saved models and data
import numpy as np
import pandas as pd
import requests                    # used to ask TMDB for movie posters
import streamlit as st
from PIL import Image              # used to make a grey "No poster" picture
from sklearn.metrics.pairwise import cosine_similarity


# ---------- 2. Basic page settings (must be the first Streamlit command) ----------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


# ---------- 3. Load the saved models and data (only once) ----------
# @st.cache_resource means Streamlit loads this file one time and then remembers it,
# so the app stays fast when the user clicks buttons.
@st.cache_resource
def load_artifacts():
    # Path(__file__).parent = the folder where app.py is saved
    artifact_path = Path(__file__).parent / "artifacts" / "movie_recommender_artifacts.joblib"
    return joblib.load(artifact_path)


try:
    art = load_artifacts()
except Exception as error:
    # Show a friendly message instead of a scary crash page
    st.error("Could not load artifacts/movie_recommender_artifacts.joblib")
    st.write("Check that the file is inside a folder called 'artifacts' next to app.py, "
             "and that requirements.txt has the same library versions as the notebook.")
    st.exception(error)
    st.stop()

# Give every saved item the SAME NAME it had in the notebook.
# This lets us copy the notebook functions below without changing them.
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
    # Return an empty list if the user is not in the training data
    if user_id not in similarity_matrix.index:
        return []

    # Get the rating pattern (vector) of this user
    user_vector = similarity_matrix.loc[[user_id]]

    # Ask for one extra neighbour because the first result is the user itself
    number_to_find = min(number_of_neighbours + 1, len(similarity_matrix))

    distances, indices = knn_model.kneighbors(user_vector, n_neighbors=number_to_find)

    neighbours = []

    for distance, index in zip(distances[0], indices[0]):
        neighbour_id = similarity_matrix.index[index]

        # Do not include the target user as their own neighbour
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
        # Skip neighbours who are not positively similar
        if similarity <= 0:
            continue

        # Only the movies this neighbour has actually rated
        neighbour_ratings = train_matrix.loc[neighbour_id].dropna()

        for movie_id, rating in neighbour_ratings.items():
            # Never recommend a movie the user already rated
            if movie_id in already_rated:
                continue

            if movie_id not in movie_scores:
                movie_scores[movie_id] = [0.0, 0.0, 0]

            movie_scores[movie_id][0] += similarity * rating
            movie_scores[movie_id][1] += similarity
            movie_scores[movie_id][2] += 1

    recommendations = []

    for movie_id, (weighted_sum, weight_total, neighbour_count) in movie_scores.items():
        # Ignore movies that too few neighbours have rated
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

    # Safety net: if the min_neighbours rule removed every movie, try again with a limit of 1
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

    # Only users from the same cluster, without the target user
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

        # Keep only movies the model knows about and ratings from 0.5 to 5.0
        if movie_id in similarity_matrix.columns and 0.5 <= rating <= 5.0:
            valid_ratings[movie_id] = rating

    if len(valid_ratings) < MIN_RATINGS_FOR_NEW_USER:
        raise ValueError(
            f"Please rate at least {MIN_RATINGS_FOR_NEW_USER} movies "
            f"(only {len(valid_ratings)} valid ratings were given).")

    # Center the ratings by this person's own average
    new_user_mean = np.mean(list(valid_ratings.values()))

    # One slot per movie, all zero to start with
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

    # Every rating identical -> nothing to compare, so use popular movies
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


# Look up the poster for one movie: movieId -> tmdbId -> TMDB -> poster link.
# @st.cache_data remembers the answer for 1 hour, so we do not ask TMDB again and again.
@st.cache_data(ttl=3600, show_spinner=False)
def get_poster_url(movie_id):
    # No key means no posters
    if not TMDB_API_KEY:
        return None

    # Find this movie's row in links.csv
    row = links[links["movieId"] == movie_id]
    if row.empty or pd.isna(row["tmdbId"].iloc[0]):
        return None

    tmdb_id = int(row["tmdbId"].iloc[0])

    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=5,
        )
        poster_path = response.json().get("poster_path") if response.ok else None
    except Exception:
        # Internet problem or TMDB is down: just show no poster
        return None

    return f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None


# ---------- Show recommendations as a grid of posters ----------
def show_recommendations(recs):
    if recs.empty:
        st.warning("No recommendations found. Try lowering 'Minimum neighbours' in the sidebar.")
        return

    movies_per_row = 5

    # Go through the recommendations 5 at a time (one row of the grid)
    for start in range(0, len(recs), movies_per_row):
        columns = st.columns(movies_per_row)
        row_movies = recs.iloc[start:start + movies_per_row]

        for column, (_, movie) in zip(columns, row_movies.iterrows()):
            with column:
                poster_url = get_poster_url(int(movie["movieId"]))
                st.image(poster_url if poster_url else make_placeholder())
                st.markdown(f"**{movie['title']}**")

                # Show the predicted rating and how many similar users rated this movie
                caption = f"⭐ {movie['predicted_rating']:.2f}"
                if pd.notna(movie["neighbour_count"]):
                    caption += f"  ·  rated by {int(movie['neighbour_count'])} similar users"
                st.caption(caption)


# ============================================================
# 6. THE APP SCREEN
# ============================================================

st.title("🎬 Movie Recommendation and User Grouping System")
st.write("KNN collaborative filtering + K-Means clustering on the MovieLens dataset.")

# ---------- Sidebar settings ----------
st.sidebar.header("Settings")

mode = st.sidebar.radio("Who are we recommending for?",
                        ["Existing MovieLens user", "I am a new user"])

method_label = st.sidebar.radio("Method", ["Cluster-assisted KNN", "Plain KNN"])
method = "cluster" if method_label == "Cluster-assisted KNN" else "knn"

number_of_recs = st.sidebar.slider("Number of recommendations", 5, 20, 10)
min_neighbours = st.sidebar.slider("Minimum neighbours who rated a movie", 1, 5,
                                   int(art["min_neighbours_default"]))


# ---------- MODE 1: existing user ----------
if mode == "Existing MovieLens user":
    all_user_ids = sorted(train_matrix.index.tolist())

    user_id = st.number_input("MovieLens user ID", min_value=int(min(all_user_ids)),
                              max_value=int(max(all_user_ids)), value=int(all_user_ids[0]), step=1)

    if st.button("Recommend movies"):
        user_id = int(user_id)

        # Show which cluster (group) this user belongs to
        cluster_row = user_clusters[user_clusters["userId"] == user_id]
        if not cluster_row.empty:
            st.info(f"User {user_id} belongs to user group (cluster) {int(cluster_row['cluster'].iloc[0])}.")

        with st.spinner("Finding similar users..."):
            if method == "cluster":
                recs = recommend_within_cluster(user_id, number_of_recs, 10, min_neighbours)
            else:
                recs = recommend_knn(user_id, number_of_recs, 10, min_neighbours)

        st.subheader("Recommended for you")
        show_recommendations(recs)


# ---------- MODE 2: new user ----------
else:
    st.subheader("Tell us what you have watched")
    st.write(f"Pick at least {MIN_RATINGS_FOR_NEW_USER} movies you have seen and rate them. "
             "Use different ratings (not all the same) for better results.")

    # Build a movieId -> title lookup from the popular-movies list
    title_lookup = dict(zip(movies_to_rate["movieId"], movies_to_rate["title"]))

    # Chosen movies are kept in the session so they do not disappear when the page refreshes
    chosen_ids = st.multiselect("Search and select movies you have seen",
                                options=list(title_lookup.keys()),
                                format_func=lambda movie_id: title_lookup[movie_id])

    # One slider per selected movie
    new_ratings = {}
    for movie_id in chosen_ids:
        new_ratings[movie_id] = st.slider(title_lookup[movie_id], 0.5, 5.0, 3.0, 0.5,
                                          key=f"rating_{movie_id}")

    if st.button("Recommend movies"):
        try:
            with st.spinner("Finding your group and similar users..."):
                cluster_number = predict_new_user_cluster(new_ratings)
                recs = recommend_for_new_user(new_ratings, number_of_recs, 10, min_neighbours, method)

            st.info(f"You were placed in user group (cluster) {cluster_number}.")
            st.subheader("Recommended for you")
            show_recommendations(recs)
        except ValueError as error:
            # Happens if the person rated too few movies
            st.warning(str(error))


# ---------- Footer: TMDB asks for this attribution ----------
st.markdown("---")
st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")
