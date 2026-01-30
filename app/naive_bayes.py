from sklearn.naive_bayes import MultinomialNB


def nb_model():
    """
    Membuat dan mengembalikan model Multinomial Naive Bayes
    untuk klasifikasi sentimen teks.
    """
    return MultinomialNB()
