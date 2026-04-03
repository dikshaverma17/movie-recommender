import streamlit as st
import pickle
import pandas as pd
import requests
import time

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

st.set_page_config(page_title="Movie Recommender", layout="wide")

# ---------------- CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0E1117;
}
.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 30px;
}
.card {
    text-align: center;
}
.movie-title {
    font-size: 14px;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------
movies_dict = pickle.load(open('movies_dict.pkl', 'rb'))
movies = pd.DataFrame(movies_dict)

# ---------------- POSTER ----------------
def fetch_poster(movie_id):
    api_key = "YOUR_API_KEY"
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=d0194200b55cd75a5c78ac33c4172537&language=en-US"
    try:
        data = requests.get(url).json()
        if data.get('poster_path'):
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
        else:
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching poster for movie ID {movie_id}: {e}")
        return None

# ---------------- RECOMMEND ----------------
def recommend(movie):
    cv = CountVectorizer(max_features=3000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()

    similarity = cosine_similarity(vectors)

    movie_index = movies[movies['original_title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    names = []
    posters = []

    for i in movies_list:
        names.append(movies.iloc[i[0]].original_title)
        posters.append(fetch_poster(movies.iloc[i[0]].id))
        time.sleep(0.1)  # Small delay to avoid rate limiting

    return names, posters

# ---------------- UI ----------------
st.markdown('<div class="title">🎬 Movie Recommender</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Find movies similar to your taste</div>', unsafe_allow_html=True)

selected_movie = st.selectbox("Choose a movie", movies['original_title'].values)

if st.button("Recommend"):
    names, posters = recommend(selected_movie)

    st.markdown("## 🎯 Recommendations")

    # Row 1 (3 movies)
    cols = st.columns(3)
    for i in range(3):
        with cols[i]:
            if posters[i]:
                st.image(posters[i], width=180)
            st.markdown(f"<div class='movie-title'>{names[i]}</div>", unsafe_allow_html=True)

    # Row 2 (2 movies)
    col1, col2, col3 = st.columns([1,1,1])

    with col1:
        if posters[3]:
            st.image(posters[3], width=180)
        st.markdown(f"<div class='movie-title'>{names[3]}</div>", unsafe_allow_html=True)

    with col2:
        if posters[4]:
            st.image(posters[4], width=180)
        st.markdown(f"<div class='movie-title'>{names[4]}</div>", unsafe_allow_html=True)