# SENTIMENT ANALYSIS MENGGUNAKAN NAIVE BAYES

## Identitas Mahasiswa
Nama : Al Fadhil Zikri  
NIM  : 22146050  

## Deskripsi Project
Project ini dibuat untuk memenuhi tugas Ujian Akhir Semester (UAS) dengan tujuan
membangun sistem klasifikasi sentimen teks menggunakan algoritma Naive Bayes.
Sistem ini digunakan untuk mengklasifikasikan komentar pengguna ke dalam tiga
kategori sentimen, yaitu positif, netral, dan negatif.

## Dataset
Dataset yang digunakan berupa file `raw_dataset.csv` yang berisi kumpulan teks
komentar dan label sentimen. Dataset ini kemudian diproses melalui tahap
preprocessing sebelum digunakan dalam pelatihan dan evaluasi model.

## Alur Sistem
1. Preprocessing teks (case folding, tokenizing, stopword removal, dan stemming)
2. Pembagian dataset menjadi data latih dan data uji dengan rasio 80% : 20%
3. Ekstraksi fitur teks menggunakan metode TF-IDF
4. Pelatihan model menggunakan algoritma Multinomial Naive Bayes
5. Evaluasi model menggunakan classification report dan confusion matrix
6. Prediksi sentimen untuk teks baru

## Cara Menjalankan Program
Pastikan seluruh library yang dibutuhkan telah terpasang, kemudian jalankan
perintah berikut secara berurutan melalui terminal:

pip install -r requirements.txt
python experiments/train.py
python experiments/evaluate.py
python predict_sentiment.py
