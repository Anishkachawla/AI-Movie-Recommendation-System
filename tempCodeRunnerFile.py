from flask import Flask, request, render_template
import pandas as pd
from scipy.spatial import distance
import operator

app = Flask(__name__)

# Load preprocessed movie data
try:
    movies = pd.read_csv("preprocessed_movies.csv")
    # Convert binary list columns back to actual lists.  This is crucial for the distance calculations.
    movies['genres_bin'] = movies['genres_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['cast_bin'] = movies['cast_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['director_bin'] = movies['director_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
    movies['words_bin'] = movies['words_bin'].apply(lambda x: list(map(int, x.strip('[]').split(','))))
except FileNotFoundError:
    # Handle the case where the data file is not found.  This is important for robustness.
    print("Error: 'preprocessed_movies.csv' not found.  Please ensure it is in the same directory.")
    movies = pd.DataFrame()  # Initialize an empty DataFrame to prevent errors later.

def similarity(movieId1, movieId2):
    """
    Calculates the similarity between two movies based on genre, cast, director, and keywords.
    Uses cosine distance, which is a measure of dissimilarity (lower is more similar).
    This relates to:
    -   **Heuristic Functions**: The combination of genre, cast, director, and keyword distances
        can be seen as a heuristic to estimate the similarity between movies.
    -   **Best-First Search**:  The recommendation system, in a way, performs a best-first search
        by prioritizing movies with the highest similarity to the query movie.  It explores
        the most "promising" movies first.
    -   **A* algorithm**: While not a direct implementation of A*, the similarity function could be
        considered a heuristic (h(n)), and if we had a cost associated with each movie, this
        could be adapted to resemble A*.
    Args:
        movieId1 (int): Index of the first movie in the DataFrame.
        movieId2 (int): Index of the second movie in the DataFrame.

    Returns:
        float: The combined similarity score (lower value indicates greater similarity).
    """
    if movies.empty:
        return 0.0  # Return a default value if the movies DataFrame is empty

    a = movies.iloc[movieId1]
    b = movies.iloc[movieId2]

    genreDistance = distance.cosine(a['genres_bin'], b['genres_bin'])
    castDistance = distance.cosine(a['cast_bin'], b['cast_bin'])
    directorDistance = distance.cosine(a['director_bin'], b['director_bin'])
    wordsDistance = distance.cosine(a['words_bin'], b['words_bin'])

    return genreDistance + castDistance + directorDistance + wordsDistance

def get_recommendations(name, K=10):
    """
    Gets the top K movie recommendations for a given movie title.
    This function uses a variation of a K-Nearest Neighbors (K-NN) approach, which falls under
    **Instance-based algorithms** in **Supervised Learning** (if you consider the movie ratings
    as the target variable).  Although, strictly speaking, this is content-based filtering,
    not collaborative filtering.

    Args:
        name (str): The title of the movie to find recommendations for.
        K (int, optional): The number of top recommendations to return. Defaults to 10.

    Returns:
        tuple: A tuple containing:
            - list: A list of dictionaries, where each dictionary represents a recommended movie
                    and contains its title, genres, and rating.  Returns an empty list if no movies found.
            - float: The predicted rating for the input movie, based on the average rating of its neighbors.
                    Returns None if no movies found.
            - str: An error message, or None if no error.
    """
    if movies.empty:
        return [], None, "Movie data is not available."  # Handle empty DataFrame

    new_movie = movies[movies['original_title'].str.contains(name, case=False, na=False)]
    if new_movie.empty:
        return [], None, f"Movie '{name}' not found in our database."

    new_movie = new_movie.iloc[0].to_frame().T
    base_id = new_movie['new_id'].values[0]

    distances = []
    for index, row in movies.iterrows():
        if row['new_id'] != base_id:
            dist = similarity(base_id, row['new_id'])
            distances.append((row['new_id'], dist))

    distances.sort(key=operator.itemgetter(1))
    neighbors = distances[:K]  # Get the top K closest neighbors

    recommended = []
    for neighbor_id, _ in neighbors:
        row = movies.iloc[neighbor_id]
        recommended.append({
            'title': row['original_title'],
            'genres': ', '.join(eval(row['genres'])),  # Safely convert string representation of list to list
            'rating': row['vote_average']
        })

    predicted_rating = sum([r['rating'] for r in recommended]) / K if recommended else 0.0 #handle empty list
    actual_rating = new_movie['vote_average'].values[0]

    return recommended, predicted_rating, None  # Return None for no error

@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Handles requests to the main page.
    GET:  Renders the initial page.
    POST: Processes the movie search, gets recommendations, and renders the results.
    This function demonstrates aspects of:
    -   **Well-Posed learning problems**:  The movie recommendation problem can be defined
        as a well-posed learning problem:
        -   Task: Recommending movies.
        -   Performance measure:  The accuracy of predicted ratings.
        -   Training experience:  The preprocessed movie data.
    -   **Designing a learning system**:  This code represents a simplified learning system:
        -   Data representation: Pandas DataFrame.
        -   Learning algorithm:  K-NN-like approach based on similarity.
        -    Knowledge representation:  The 'movies' DataFrame and the similarity function.
    -   **Types of machine learning**:  This is primarily **Supervised Learning** because we are using
        existing movie ratings (vote_average) to, in a way, guide the recommendations.
        It's also related to **Unsupervised Learning** as the similarity is calculated without
        explicit target labels, but the existing ratings are used for the final output.
    """
    recommendations = []
    predicted = None
    actual = None
    movie_name = ""
    error = None  # Initialize error to None

    if request.method == 'POST':
        movie_name = request.form.get('movie')  # Get the movie name from the form
        if movie_name: # only call get_recommendations if movie_name is not empty
            recommendations, predicted, error = get_recommendations(movie_name)
        else:
            error = "Please enter a movie name." # set a default error

    return render_template('index.html', recommendations=recommendations, predicted=predicted, actual=actual, movie_name=movie_name, error=error)

if __name__ == '__main__':
    app.run(debug=True)