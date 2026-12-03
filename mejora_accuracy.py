# ==========================================================
# CELDAS NUEVAS PARA COLAB: reemplazan las secciones 3, 4 y 5
# (etiquetado, división y entrenamiento). Lo demás queda igual.
# ==========================================================

# ---------- Sección 3 (nueva): etiquetas con margen ----------
# Se descartan las notas "frontera" que confunden al modelo
# (ej. 4.9 vs 5.0 o 7.4 vs 7.5) para que cada clase sea clara.
def etiqueta(n):
    if n <= 4.5:            return 'Negativo'
    if 6.0 <= n <= 7.5:     return 'Neutral'
    if n >= 9.0:            return 'Positivo'
    return None             # zona dudosa: se descarta

df['sentimiento'] = df['Reviewer_Score'].apply(etiqueta)
df_l = df.dropna(subset=['sentimiento'])
print(df_l['sentimiento'].value_counts())

N = 7000   # 21,000 registros en total
muestra = df_l.groupby('sentimiento', group_keys=False).apply(
    lambda g: g.sample(min(len(g), N), random_state=42))
print(muestra['sentimiento'].value_counts())

# ---------- Sección 4: división 80/20 ----------
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(
    muestra['limpio'], muestra['sentimiento'],
    test_size=0.2, random_state=42, stratify=muestra['sentimiento'])

# ---------- Sección 5 (nueva): búsqueda de mejores parámetros ----------
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

pipeline = Pipeline([
    ('features', FeatureUnion([
        ('palabras', TfidfVectorizer(ngram_range=(1, 3), min_df=2,
                                     max_features=150000, sublinear_tf=True)),
        ('caracteres', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                       min_df=3, max_features=150000, sublinear_tf=True)),
    ])),
    ('clf', LogisticRegression(max_iter=3000)),
])

parametros = {'clf__C': [1, 3, 10]}
busqueda = GridSearchCV(pipeline, parametros, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
busqueda.fit(X_tr, y_tr)
print('Mejor C:', busqueda.best_params_, '| accuracy CV:', round(busqueda.best_score_, 4))

modelo = busqueda.best_estimator_
# Después sigue con la sección 6 (evaluación) sin cambios.
