import re

import joblib
import streamlit as st

st.set_page_config(page_title="Analizador de Sentimientos – Hoteles", page_icon="🏨")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")


def limpiar(t: str) -> str:
    t = t.lower()
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z'\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


EMOJI = {"Positivo": "😊", "Neutral": "😐", "Negativo": "😠"}

modelo = cargar_modelo()

st.title("🏨 Analizador de Sentimientos")
st.write(
    "Clasifica reseñas de hoteles como **Positivo**, **Neutral** o **Negativo**. "
    "Modelo TF-IDF + Regresión Logística entrenado con *515K Hotel Reviews Data in Europe*."
)
st.info("El modelo fue entrenado con reseñas en inglés: escribe tu reseña en inglés.")

ejemplos = {
    "(escribir mi propia reseña)": "",
    "Positiva": "Great staff and spotless room, I would definitely come back.",
    "Negativa": "Noisy, dirty and overpriced. The worst hotel I have stayed in.",
    "Neutral / ambigua": "Location was fine but the room was small and breakfast average.",
}
elegido = st.selectbox("Ejemplos rápidos", list(ejemplos))
texto = st.text_area("Reseña:", value=ejemplos[elegido], height=150)

if st.button("Analizar Sentimiento", type="primary"):
    limpio = limpiar(texto)
    if len(limpio.split()) < 2:
        st.warning("Escribe una reseña un poco más larga.")
    else:
        probs = modelo.predict_proba([limpio])[0]
        i = probs.argmax()
        clase = modelo.classes_[i]
        st.subheader(f"{EMOJI.get(clase, '')} Sentimiento: {clase}")
        st.metric("Confianza del modelo", f"{probs[i] * 100:.1f}%")
        st.bar_chart({c: float(p) for c, p in zip(modelo.classes_, probs)})

st.caption("Computación en la Nube – Ing. Asalia Zavala · Stephanie Mercedes Machado Alvarado")
