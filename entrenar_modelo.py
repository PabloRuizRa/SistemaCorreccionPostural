import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, StratifiedKFold
from sklearn.pipeline import make_pipeline 
from sklearn.preprocessing import StandardScaler 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- CONFIGURACIÓN DE ARCHIVOS ---
ARCHIVO_DATASET = 'dataset_angulos_sentadilla.csv'
ARCHIVO_MODELO = 'modelo_sentadilla_angulos.pkl'

# ===========================================================
# 1. CARGA Y EXPLORACIÓN INICIAL DE DATOS
# ===========================================================
print("--- CARGANDO DATASET ---")
try:
    df = pd.read_csv(ARCHIVO_DATASET)
except FileNotFoundError:
    print(f"ERROR: No se encontró {ARCHIVO_DATASET}. Ejecuta el script crear_dataset.py primero.")
    exit()

# Separar las características (X) de la variable objetivo/etiqueta (y)
X = df.drop('clase', axis=1)
y = df['clase']

print(f"Total de muestras recolectadas: {len(df)}")
print(f"Distribución de clases en el dataset:\n{y.value_counts()}")

# ===========================================================
# 2. DIVISIÓN DE DATOS: ENTRENAMIENTO Y PRUEBA (80/20)
# ===========================================================
# El 80% se destina al entrenamiento y validación cruzada.
# El 20% se reserva exclusivamente para la prueba final (Matriz de Confusión).
# 'stratify=y' asegura que ambos conjuntos tengan la misma proporción de clases.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.20, 
    random_state=42, 
    stratify=y
)

print(f"\nDatos de Entrenamiento: {len(X_train)} | Datos de Prueba (Final): {len(X_test)}")

# ===========================================================
# 3. CONFIGURACIÓN DEL PIPELINE DE MACHINE LEARNING
# ===========================================================
# Pipeline que aplica estandarización de características (StandardScaler) 
# seguido del clasificador Random Forest.
# 'class_weight=balanced' penaliza errores en clases minoritarias debido al desbalance.
pipeline = make_pipeline(
    StandardScaler(), 
    RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
)

# -----------------------------------------------------------
# VALIDACIÓN 1: VALIDACIÓN CRUZADA ESTRATIFICADA (k-Fold)
# -----------------------------------------------------------
print("\n--- EJECUTANDO VALIDACIÓN CRUZADA (k=5) ---")
# Evaluamos únicamente con el conjunto de entrenamiento para no contaminar los resultados
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X_train, y_train, cv=kfold, scoring='accuracy')

print(f"Puntajes de exactitud de cada Fold: {scores}")
print(f"Promedio de Exactitud (Cross-Val): {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

# -----------------------------------------------------------
# VALIDACIÓN 2: CURVAS DE APRENDIZAJE (Learning Curves)
# -----------------------------------------------------------
# Ayuda a diagnosticar problemas de sobreajuste (Overfitting) o subajuste (Underfitting).
print("\n--- GENERANDO CURVAS DE APRENDIZAJE ---")

train_sizes, train_scores, validation_scores = learning_curve(
    estimator=pipeline,
    X=X_train,
    y=y_train,
    cv=kfold,
    scoring='accuracy',
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10) # Evaluar progresivamente en 10 puntos del volumen de datos
)

# Calcular promedios y desviaciones estándar para las bandas de confianza
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(validation_scores, axis=1)
val_std = np.std(validation_scores, axis=1)

# Graficar Curvas de Aprendizaje usando Matplotlib
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, color='blue', marker='o', markersize=5, label='Exactitud Entrenamiento')
plt.fill_between(train_sizes, train_mean + train_std, train_mean - train_std, alpha=0.15, color='blue')

plt.plot(train_sizes, val_mean, color='green', linestyle='--', marker='s', markersize=5, label='Exactitud Validación (Cross-Val)')
plt.fill_between(train_sizes, val_mean + val_std, val_mean - val_std, alpha=0.15, color='green')

plt.grid(True)
plt.title('Curvas de Aprendizaje (Learning Curve) - Validación del Modelo')
plt.xlabel('Tamaño del Conjunto de Entrenamiento (Muestras)')
plt.ylabel('Exactitud (Accuracy)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show() # Gráfica para el análisis metodológico en la documentación de la tesis

# ===========================================================
# 4. ENTRENAMIENTO FINAL Y EVALUACIÓN CON EL TEST SET
# ===========================================================
print("\n--- ENTRENANDO MODELO FINAL ---")
pipeline.fit(X_train, y_train)

print("Evaluando rendimiento definitivo en el Set de Prueba (20% no visto)...")
y_pred = pipeline.predict(X_test)

# Reporte formal impreso con Precision, Recall y F1-Score por cada clase
print("\nREPORTE DE CLASIFICACIÓN FINAL:")
print(classification_report(y_test, y_pred))

# Generación de la Matriz de Confusión Gráfica usando Seaborn
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues', 
    xticklabels=pipeline.classes_, 
    yticklabels=pipeline.classes_
)
plt.title('Matriz de Confusión - Test Set de Evaluación Final (20%)')
plt.ylabel('Etiqueta Real (Verdad Terreno)')
plt.xlabel('Predicción del Modelo IA')
plt.tight_layout()
plt.show() # Gráfica fundamental para defender el comportamiento del clasificador

# ===========================================================
# 5. PERSISTENCIA DEL MODELO (GUARDADO DE ARTIFACTO)
# ===========================================================
with open(ARCHIVO_MODELO, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"\n¡ÉXITO: Modelo entrenado y validado guardado en {ARCHIVO_MODELO}!")