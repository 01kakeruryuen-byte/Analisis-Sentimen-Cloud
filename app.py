import streamlit as st
import pickle
import os

from preprocessing import preprocess_text

# =====================================================
# LOAD MODEL DAN TF-IDF
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "decision_tree_model.pkl")
tfidf_path = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)

with open(tfidf_path, "rb") as file:
    tfidf = pickle.load(file)

# =====================================================
# TAMPILAN APLIKASI
# =====================================================

st.set_page_config(
    page_title="Analisis Sentimen",
    page_icon="😊",
    layout="centered"
)

st.title("Analisis Sentimen dalam Bahasa Indonesia")

st.write(
    """
    Aplikasi ini menggunakan algoritma **Decision Tree**
    dengan fitur **TF-IDF** untuk melakukan analisis sentimen
    terhadap kalimat berbahasa Indonesia.
    """
)

# =====================================================
# INPUT
# =====================================================

input_text = st.text_area(
    "Masukkan Kalimat:",
    height=150
)

# =====================================================
# PREDIKSI
# =====================================================

if st.button("Prediksi Sentimen"):

    if input_text.strip() == "":
        st.warning("Masukkan kalimat terlebih dahulu.")
    else:

        # Preprocessing
        processed = preprocess_text(input_text)

        # TF-IDF
        vector = tfidf.transform([processed])

        # Prediksi
        prediction = model.predict(vector)[0]

        st.markdown("---")

        st.subheader("Hasil Prediksi")

        if prediction.lower() == "positive":
            st.success("🟢 Sentimen Positif")

        elif prediction.lower() == "negative":
            st.error("🔴 Sentimen Negatif")

        else:
            st.info("🟡 Sentimen Netral")

        with st.expander("Lihat hasil preprocessing"):
            st.write(processed)