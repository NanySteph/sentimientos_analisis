import re

import joblib
import streamlit as st
from deep_translator import GoogleTranslator

st.set_page_config(page_title="Analizador de Sentimientos – Hoteles", page_icon="🏨")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")


@st.cache_data(show_spinner=False)
def traducir(texto: str) -> str:
    """Traduce la reseña al inglés (idioma del modelo). Si falla, usa el texto original."""
    try:
        return GoogleTranslator(source="auto", target="en").translate(texto) or texto
    except Exception:
        return texto


def limpiar(t: str) -> str:
    t = t.lower()
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z'\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


EMOJI = {"Positivo": "😊", "Neutral": "😐", "Negativo": "😠"}

modelo = cargar_modelo()

st.title("🏨 Analizador de Sentimientos")
st.write(
    "Escribe una reseña de hotel **en español** (o en otro idioma) y el modelo la clasificará como "
    "**Positivo**, **Neutral** o **Negativo**."
)

ejemplos = {
    "(escribir mi propia reseña)": "",
    "Positiva": "El personal fue muy amable y la habitación estaba impecable. ¡Volvería sin dudarlo!",
    "Negativa": "Sucio, ruidoso y carísimo. La peor experiencia que he tenido en un hotel.",
    "Neutral / ambigua": "La ubicación estaba bien, pero la habitación era pequeña y el desayuno normal.",
}
elegido = st.selectbox("Ejemplos rápidos", list(ejemplos))
texto = st.text_area("Reseña:", value=ejemplos[elegido], height=150)

if st.button("Analizar Sentimiento", type="primary"):
    if len(texto.split()) < 2:
        st.warning("Escribe una reseña un poco más larga.")
    else:
        with st.spinner("Analizando..."):
            en = traducir(texto)
            probs = modelo.predict_proba([limpiar(en)])[0]
        i = probs.argmax()
        clase = modelo.classes_[i]
        st.subheader(f"{EMOJI.get(clase, '')} Sentimiento: {clase}")
        st.metric("Confianza del modelo", f"{probs[i] * 100:.1f}%")
        st.bar_chart({c: float(p) for c, p in zip(modelo.classes_, probs)})
        with st.expander("Ver texto procesado por el modelo"):
            st.write(en)

st.caption("Computación en la Nube – Ing. Asalia Zavala · Stephanie Mercedes Machado Alvarado")
