# Sistema de corrección postural asistido por visión computarizada e IA

Prototipo desarrollado como Trabajo de Título de Ingeniería en Informática (Universidad Técnica Federico Santa María, Sede Viña del Mar).

El programa analiza un **video grabado de una sentadilla** y genera un **video de reporte**. El reporte muestra el esqueleto detectado, el estado de cada momento del ejercicio y mensajes de corrección.

> **¿Por qué video grabado y no tiempo real?** Mientras se hace el ejercicio es difícil mirar una pantalla. Al analizar el video después, se puede revisar la retroalimentación con calma y se procesan todos los fotogramas sin apuro. MediaPipe también permite el análisis en vivo, pero queda como trabajo futuro.

## Qué hace

1. Detecta 33 puntos del cuerpo en cada fotograma con **MediaPipe Pose** (PoseLandmarker).
2. Calcula 6 atributos biomecánicos:
   - ángulo de cada rodilla;
   - inclinación del torso;
   - alineación de rodillas respecto de los tobillos;
   - desnivel de cadera;
   - diferencia de flexión entre rodillas.
3. Un modelo **Random Forest** (scikit-learn) clasifica la ejecución en 6 clases.
4. Dibuja el resultado sobre el video y lo exporta como `.mp4`.

## Contenido del repositorio

| Archivo | Para qué sirve |
|---|---|
| `sistema_final.py` | Analiza `video_usuario.mp4` y genera `reporte_correccion.mp4`. |
| `entrenar_modelo.py` | Entrena el modelo y muestra la validación cruzada, la curva de aprendizaje y la matriz de confusión. Guarda `modelo_sentadilla_angulos.pkl`. |
| `crear_dataset.py` | Recorre `dataset_videos/` y genera `dataset_angulos_sentadilla.csv`, con una fila por fotograma con pose detectada. Si falta `pose_landmarker_full.task`, lo descarga. |
| `dataset_angulos_sentadilla.csv` | Atributos ya calculados: 45.969 fotogramas, 6 clases. |
| `requirements.txt` | Versiones de las librerías con que se probó el sistema. |

Estos archivos **no se incluyen** en el repositorio (ver `.gitignore`):

- Los videos del dataset: pesan cerca de 2,6 GB y muestran el rostro de personas.
- El modelo entrenado `modelo_sentadilla_angulos.pkl` (unos 98 MB): se genera con `entrenar_modelo.py`.
- El modelo de pose `pose_landmarker_full.task` (unos 9 MB): se descarga de Google.

## Requisitos

- Python 3.10 (probado con 3.10.5 en Windows 10).
- No necesita GPU.

## Instalación (Windows, PowerShell)

```powershell
git clone https://github.com/PabloRuizRa/SistemaCorreccionPostural.git
cd SistemaCorreccionPostural
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

- Si PowerShell no deja activar el entorno, ejecuta antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
- En macOS o Linux, crea el entorno con `python3.10 -m venv .venv` y actívalo con `source .venv/bin/activate`.

## Uso paso a paso

### 1. Descargar el modelo de pose de MediaPipe

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -OutFile "pose_landmarker_full.task"
```

`crear_dataset.py` lo descarga por sí solo, pero `sistema_final.py` no. Por eso este paso es necesario si solo quieres analizar un video.

### 2. Generar el modelo entrenado

```powershell
python entrenar_modelo.py
```

- Tarda unos minutos.
- Muestra en consola la exactitud de cada *fold* y el reporte por clase.
- Abre dos ventanas: la curva de aprendizaje y la matriz de confusión. **Ciérralas para que el script continúe.**
- Al terminar crea `modelo_sentadilla_angulos.pkl`.

El archivo `.pkl` debe usarse con la misma versión de scikit-learn con que se creó (1.6.1, la de `requirements.txt`).

### 3. Grabar el video

- Cámara **de frente**, a la altura de la cadera y a unos 2 a 3 metros.
- Cuerpo completo visible, de cabeza a pies, y **una sola persona** en el cuadro.
- Buena iluminación y ropa que deje ver la posición de las rodillas.
- Formato vertical. Si el video es horizontal, el programa lo gira 90° automáticamente.
- Empieza de pie, haz las repeticiones y termina de pie.

Guarda el video como `video_usuario.mp4` en la carpeta del proyecto. También puedes cambiar el nombre en la variable `VIDEO_ENTRADA` de `sistema_final.py`.

### 4. Ejecutar el análisis

```powershell
python sistema_final.py
```

Se abre una ventana con una vista previa reducida mientras se procesa el video. La tecla `Esc` detiene el proceso y conserva lo procesado hasta ese momento. El resultado queda en `reporte_correccion.mp4`.

## Cómo leer el reporte

- **Color del esqueleto:**
  - azul: neutral (de pie o preparándose para bajar);
  - verde: ejecución correcta;
  - rojo: se detectó un error.
- **Panel superior:** el estado actual y la barra *IA CONFIANZA*, que indica la probabilidad que asigna el modelo.
- **Panel inferior:** las instrucciones de corrección.

| Clase detectada | Mensaje en pantalla |
|---|---|
| `correcta` | EXCELENTE |
| `falta_profundidad` | CORRIGE: BAJA MAS |
| `inclinacion_torso` | CORRIGE: PECHO ARRIBA |
| `valgo_rodilla` (rodillas hacia adentro) | CORRIGE: RODILLAS AFUERA |
| `varo_rodilla` (rodillas hacia afuera) | CORRIGE: RODILLAS ADENTRO |
| `asimetria` | CORRIGE: PESO DESIGUAL |

Si se detecta más de un error a la vez, el estado dice *MULTIPLES ERRORES* y los mensajes se muestran uno sobre otro.

## Cómo decide el sistema

1. **Fase neutral.** Si ambas rodillas están sobre 110°, la persona está de pie. El estado es *neutral* y no se consulta el modelo.
2. **Clasificación.** Durante el descenso, el Random Forest entrega una probabilidad para cada clase.
3. **Suavizado.** Se promedian las probabilidades de los últimos 7 fotogramas para evitar parpadeos en el diagnóstico.
4. **Umbral.** Un error se informa solo si su probabilidad promedio llega al 70 % (`UMBRAL_DETECCION`).
5. **Filtro de ángulos.** Para valgo y varo hay además un filtro según el ángulo promedio de las rodillas.

Estos valores se pueden ajustar al inicio de `sistema_final.py`:

- `VIDEO_ENTRADA` y `VIDEO_SALIDA`: nombres de los videos;
- `UMBRAL_DETECCION`: umbral de probabilidad;
- `deque(maxlen=7)`: tamaño de la ventana de suavizado.

## Reconstruir el dataset (opcional)

Para generar el CSV desde tus propios videos, ordénalos así (el nombre de cada carpeta es la etiqueta de la clase):

```
dataset_videos/
├── asimetria/
├── correcta/
├── falta_profundidad/
├── inclinacion_torso/
├── valgo_rodilla/
└── varo_rodilla/
```

Luego ejecuta los dos scripts. `crear_dataset.py` **sobrescribe** el CSV existente.

```powershell
python crear_dataset.py
python entrenar_modelo.py
```

## Resultados reportados en la tesis

- Exactitud de 92 % y F1 macro de 0,92 sobre el 20 % de prueba (9.194 fotogramas).
- Validación cruzada de 5 *folds* sobre el 80 % de entrenamiento: 89,6 % de exactitud promedio.

## Limitaciones conocidas

- Evalúa un solo ejercicio (sentadilla), con vista frontal y una persona por cuadro.
- El dataset proviene de pocas personas e incluye grabaciones repetidas.
- La división entre entrenamiento y prueba se hizo por fotograma. Por eso, fotogramas casi idénticos de un mismo video pueden quedar en ambos conjuntos, y las métricas pueden ser optimistas frente a personas nuevas.
- El siguiente paso es validar separando por video y por persona (por ejemplo, con `GroupKFold`) y ampliar el dataset.

## Créditos

- Autor: Pablo Ruiz.
- Trabajo de Título: *Sistema de corrección postural asistido por visión computarizada e inteligencia artificial integrado a aplicación móvil*.
- El modelo de pose es MediaPipe PoseLandmarker de Google, con licencia Apache 2.0.
