import os
import re
import string
import pandas as pd
from nltk.corpus import stopwords

# =====================================================
# LOAD KAMUS NORMALISASI
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

kamus_path = os.path.join(BASE_DIR, "new_kamusalay.csv")

kamus_alay = pd.read_csv(
    kamus_path,
    header=None,
    names=["slang", "formal"],
    encoding="latin-1"
)

normalisasi_dict = dict(zip(kamus_alay["slang"], kamus_alay["formal"]))

# =====================================================
# STOPWORD
# =====================================================

try:
    stop_words = set(stopwords.words("indonesian"))
except LookupError:
    import nltk
    nltk.download("stopwords")
    stop_words = set(stopwords.words("indonesian"))

# =====================================================
# CLEANING
# =====================================================

def clean_text(text):
    text = str(text)

    # Hapus URL
    text = re.sub(r"http\S+|www\S+", "", text)

    # Hapus mention
    text = re.sub(r"@\w+", "", text)

    # Hapus hashtag (# saja)
    text = text.replace("#", "")

    # Hapus angka
    text = re.sub(r"\d+", "", text)

    # Hapus tanda baca
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Sisakan huruf dan spasi
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Hilangkan spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text

# =====================================================
# PREPROCESSING
# =====================================================

def preprocess_text(text):

    # Cleaning
    text = clean_text(text)

    # Case Folding
    text = text.lower()

    # Tokenizing
    tokens = text.split()

    # Text Normalization
    tokens = [
        normalisasi_dict.get(word, word)
        for word in tokens
    ]

    # Stopword Removal
    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    # Gabungkan kembali menjadi kalimat
    processed_text = " ".join(tokens)

    return processed_text