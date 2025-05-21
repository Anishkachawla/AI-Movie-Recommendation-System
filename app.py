from flask import Flask, request, render_template
import pandas as pd
from scipy.spatial import distance
import operator
from sklearn.metrics import pairwise_distances

app = Flask(__name__)

try:
    movies = pd.read_csv("preprocessed_movies.csv")
    movies['genres_bin'] = movies['genres_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['cast_bin'] = movies['cast_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['director_bin'] = movies['director_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['words_bin'] = movies['words_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
except FileNotFoundError:
    print("Error: 'preprocessed_movies.csv' not found.")
    movies = pd.DataFrame()


def similarity(movieId1, movieId2):
    if movies.empty:
        return 1.0

    a = movies.iloc[movieId1]
    b = movies.iloc[movieId2]

    genreDistance = distance.cosine(a['genres_bin'], b['genres_bin'])
    castDistance = distance.cosine(a['cast_bin'], b['cast_bin'])
    directorDistance = distance.cosine(a['director_bin'], b['director_bin'])
    wordsDistance = distance.cosine(a['words_bin'], b['words_bin'])

    return genreDistance + castDistance + directorDistance + wordsDistance



def get_recommendations(name, K=10):
    if movies.empty:
        return [], None, "Movie data is not available."

    print(f"Searching for movie: '{name}'")
    new_movie = movies[movies['original_title'].str.contains(name, case=False, na=False)]
    print(f"Number of matching movies: {len(new_movie)}")

    if new_movie.empty:
        print(f"Movie '{name}' not found in database.")
        return [], None, f"Movie '{name}' not found."

    new_movie = new_movie.iloc[0].to_frame().T
    base_id = new_movie['new_id'].values[0]
    actual_rating = new_movie['vote_average'].values[0] #get actual rating

    distances = []
    for index, row in movies.iterrows():
        if row['new_id'] != base_id:
            dist = similarity(base_id, row['new_id'])
            distances.append((row['new_id'], dist))

    distances.sort(key=operator.itemgetter(1))
    neighbors = distances[:K]

    recommended = []
    total_ratings = 0
    for neighbor_id, _ in neighbors:
        row = movies.iloc[neighbor_id]
        recommended.append({
            'title': row['original_title'],
            'genres': ', '.join(eval(row['genres'])),
            'rating': row['vote_average']
        })
        total_ratings += row['vote_average']

    predicted_rating = total_ratings / K if recommended else 0.0
    print(f"Actual rating from DataFrame: {actual_rating}")
    return recommended, predicted_rating, actual_rating



@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    predicted = None
    actual = None
    movie_name = ""
    error = None

    if request.method == 'POST':
        movie_name = request.form.get('movie')
        if movie_name:
            recommendations, predicted, actual = get_recommendations(movie_name)
        else:
            error = "Please enter a movie name."
            actual = None
    print(f"Movie name from form: {movie_name}")
    print(f"Actual rating to be passed to template: {actual}")
    return render_template('index.html', recommendations=recommendations, predicted=predicted, actual=actual, movie_name=movie_name, error=error)

if __name__ == '__main__':
    app.run(debug=True)
