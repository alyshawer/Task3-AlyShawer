import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset

data = {

    "Movie": [

        "Avengers",
        "Batman",
        "Titanic",
        "Interstellar",
        "Star Wars",
        "Conjuring",
        "The Notebook",
        "Insidious"

    ],

    "Features": [

        "action superhero marvel",
        "action superhero dc",
        "romance drama love",
        "sci-fi space future",
        "action sci-fi space",
        "horror supernatural",
        "romance drama emotional",
        "horror supernatural scary"

    ]

}

df = pd.DataFrame(data)

# Take user preferences

user_input = input(
    "Enter your interests (example: action sci-fi): "
)

# Add user preferences temporarily

user_row = pd.DataFrame({

    "Movie": ["USER"],
    "Features": [user_input.lower()]

})

temp_df = pd.concat([df, user_row], ignore_index=True)

# Convert text into vectors

vectorizer = CountVectorizer()

feature_matrix = vectorizer.fit_transform(
    temp_df["Features"]
)

# Calculate similarity

similarity = cosine_similarity(feature_matrix)

# User is last row

user_scores = similarity[-1][:-1]

df["Similarity Score"] = user_scores

# Sort recommendations

recommendations = df.sort_values(
    by="Similarity Score",
    ascending=False
)

print("\nTop Recommendations:\n")

for index, row in recommendations.head(5).iterrows():

    print(

        row["Movie"],
        " | Score:",
        round(row["Similarity Score"],2)

    )