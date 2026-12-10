import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- CONFIGURACIÓN DE ARCHIVOS ---
ARCHIVO_DATASET = 'dataset_sentadilla_v2.csv'
ARCHIVO_MODELO = 'modelo_sentadilla_v2.pkl'
COLUMNAS_ID = ['clase', 'video', 'repeticion', 'fotograma']

# ===========================================================
# 1. CARGA Y EXPLORACIÓN INICIAL DE DATOS
# ===========================================================
print("--- CARGANDO DATASET ---")
try:
    df = pd.read_csv(ARCHIVO_DATASET)
except FileNotFoundError:
    print(f"ERROR: No se encontró {ARCHIVO_DATASET}. Ejecuta el script crear_dataset_v2.py primero.")
    exit()

X = df.drop(columns=COLUMNAS_ID)
y = df['clase']
videos = df['video']

print(f"Fotogramas dentro de repeticiones: {len(df)} | Videos únicos: {videos.nunique()}")
print(f"Videos por clase:\n{df.groupby('clase')['video'].nunique()}")

# ===========================================================
# 2. CONFIGURACIÓN DEL MODELO
# ===========================================================
def crear_modelo():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced', random_state=42, n_jobs=-1)

# -----------------------------------------------------------
# VALIDACIÓN: VALIDACIÓN CRUZADA POR VIDEO (k=5)
# -----------------------------------------------------------
print("\n--- EJECUTANDO VALIDACIÓN CRUZADA POR VIDEO (k=5) ---")
validacion = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
resultados = []
veredictos = []

for k, (idx_entrenamiento, idx_prueba) in enumerate(validacion.split(X, y, videos)):
    modelo = crear_modelo().fit(X.iloc[idx_entrenamiento], y.iloc[idx_entrenamiento])
    prueba = df.iloc[idx_prueba][['clase', 'video', 'repeticion']]
    probabilidades = pd.DataFrame(modelo.predict_proba(X.iloc[idx_prueba]), columns=modelo.classes_, index=prueba.index)
    tabla = pd.concat([prueba, probabilidades], axis=1)

    por_repeticion = tabla.groupby(['video', 'repeticion'])
    real_repeticion = por_repeticion['clase'].first()
    veredicto_repeticion = por_repeticion[list(modelo.classes_)].mean().idxmax(axis=1)
    por_video = tabla.groupby('video')
    real_video = por_video['clase'].first()
    veredicto_video = por_video[list(modelo.classes_)].mean().idxmax(axis=1)

    resultados.append({
        'fotograma': accuracy_score(prueba['clase'], probabilidades.idxmax(axis=1)),
        'repeticion': accuracy_score(real_repeticion, veredicto_repeticion),
        'video': accuracy_score(real_video, veredicto_video),
    })
    veredictos.append(pd.DataFrame({'real': real_repeticion, 'prediccion': veredicto_repeticion}))
    print(f"Fold {k + 1}: fotogramas {resultados[-1]['fotograma']:.4f} | repeticiones {resultados[-1]['repeticion']:.4f} | videos {resultados[-1]['video']:.4f} ({len(real_video)} videos de prueba)")

resultados = pd.DataFrame(resultados)
print()
for nivel in ['fotograma', 'repeticion', 'video']:
    print(f"Exactitud por {nivel}: {resultados[nivel].mean():.4f} (desviación estándar {resultados[nivel].std(ddof=0):.4f})")

veredictos = pd.concat(veredictos)
print("\nREPORTE POR REPETICIÓN (VIDEOS QUE EL MODELO NO VIO AL ENTRENAR):")
print(classification_report(veredictos['real'], veredictos['prediccion']))

clases = sorted(y.unique())
cm = confusion_matrix(veredictos['real'], veredictos['prediccion'], labels=clases)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=clases,
    yticklabels=clases
)
plt.title('Matriz de Confusión por Repetición - Validación Cruzada por Video (k=5)')
plt.ylabel('Etiqueta Real (Verdad Terreno)')
plt.xlabel('Predicción del Modelo IA')
plt.tight_layout()
plt.show()

# ===========================================================
# 3. ENTRENAMIENTO FINAL CON TODOS LOS VIDEOS
# ===========================================================
print("\n--- ENTRENANDO MODELO FINAL ---")
modelo = crear_modelo().fit(X, y)
importancias = pd.Series(modelo.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"Importancia de cada atributo:\n{importancias.round(3)}")

# ===========================================================
# 4. PERSISTENCIA DEL MODELO (GUARDADO DE ARTIFACTO)
# ===========================================================
with open(ARCHIVO_MODELO, 'wb') as f:
    pickle.dump(modelo, f)

print(f"\n¡ÉXITO: Modelo v2 entrenado y validado guardado en {ARCHIVO_MODELO}!")
