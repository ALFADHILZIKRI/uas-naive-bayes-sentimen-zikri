import sys
import os

# Menambahkan root project ke sys.path agar folder app dikenali
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import joblib
from app.preprocess_text import preprocess


def label_to_text(label):
    if label == 2:
        return "Positif"
    elif label == 1:
        return "Netral"
    elif label == 0:
        return "Negatif"
    else:
        return "Tidak Diketahui"


def main():
    # Load model dan vectorizer
    model = joblib.load("model_nb_zikri.pkl")
    vectorizer = joblib.load("tfidf_zikri.pkl")

    # Input teks dari user
    text = input("Masukkan komentar: ")

    # Preprocessing
    clean_text = preprocess(text)

    # Transform ke TF-IDF
    vector = vectorizer.transform([clean_text])

    # Prediksi
    hasil = model.predict(vector)[0]

    print("Hasil Prediksi Sentimen:", label_to_text(hasil))


if __name__ == "__main__":
    main()
