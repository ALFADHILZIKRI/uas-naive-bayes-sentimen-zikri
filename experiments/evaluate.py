import sys
import os

# Menambahkan root project ke sys.path agar folder app dikenali
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


def evaluate():
    # Load dataset hasil preprocessing
    df = pd.read_csv("data/processed_dataset.csv")

    # Fitur dan label
    X = df["clean_text"]
    y = df["sentiment"]

    # Split data (20% data uji)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Load model dan TF-IDF
    model = joblib.load("model_nb_zikri.pkl")
    vectorizer = joblib.load("tfidf_zikri.pkl")

    # Transform data uji
    X_test_tfidf = vectorizer.transform(X_test)

    # Prediksi
    y_pred = model.predict(X_test_tfidf)

    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred))
    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate()
