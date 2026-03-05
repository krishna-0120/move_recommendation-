import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres to feature vectors
cv = CountVectorizer()
count_matrix = cv.fit_transform(movies['genres'])

# Calculate similarity
similarity = cosine_similarity(count_matrix)

# Function to recommend movies
def recommend(movie_title):

    if movie_title not in movies['title'].values:
        print("Movie not found in dataset")
        return

    movie_index = movies[movies['title'] == movie_title].index[0]

    similarity_scores = list(enumerate(similarity[movie_index]))

    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    for i in similarity_scores[1:6]:
        print(movies.iloc[i[0]].title)

# User input
movie_name = input("Enter a movie name: ")

recommend(movie_name)