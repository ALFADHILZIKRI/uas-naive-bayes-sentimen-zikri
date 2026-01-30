import sys
import os

# Menambahkan root project ke sys.path agar folder app bisa dikenali
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from app.preprocess_text import preprocess
from app.feature_engineering import tfidf_vectorizer
from app.naive_bayes import nb_model


def train():
    # Load dataset
    df = pd.read_csv("data/raw_dataset.csv")

    # Preprocessing teks
    df["clean_text"] = df["review_text"].apply(preprocess)

    # Simpan dataset hasil preprocessing
    df.to_csv("data/processed_dataset.csv", index=False)

    # Fitur dan label
    X = df["clean_text"]
    y = df["sentiment"]

    # Split data 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # TF-IDF Vectorization
    vectorizer = tfidf_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Training model Naive Bayes
    model = nb_model()
    model.fit(X_train_tfidf, y_train)

    # Simpan model dan vectorizer
    joblib.dump(model, "model_nb_zikri.pkl")
    joblib.dump(vectorizer, "tfidf_zikri.pkl")

    print("Training selesai dan model tersimpan")


if __name__ == "__main__":
    train()
