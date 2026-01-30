import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Download resource NLTK (aman kalau dipanggil berulang)
nltk.download("punkt")
nltk.download("stopwords")

# Stopword Bahasa Indonesia
stopwords_id = set(stopwords.words("indonesian"))

# Stemmer Sastrawi
stemmer = StemmerFactory().create_stemmer()


def preprocess(text):
    """
    Melakukan preprocessing teks:
    - Case folding
    - Menghapus karakter non-huruf
    - Tokenizing
    - Stopword removal
    - Stemming
    """
    # Case folding
    text = text.lower()

    # Hapus angka dan simbol
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenizing
    tokens = word_tokenize(text)

    # Stopword removal
    tokens = [token for token in tokens if token not in stopwords_id]

    # Stemming
    tokens = [stemmer.stem(token) for token in tokens]

    # Gabungkan kembali token
    return " ".join(tokens)
