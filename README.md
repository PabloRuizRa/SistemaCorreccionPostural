# Sistema de corrección postural asistido por visión computarizada e IA

Prototipo desarrollado como Trabajo de Título de Ingeniería en Informática (Universidad Técnica Federico Santa María, Sede Viña del Mar).

El programa analiza un **video grabado de una sentadilla** y genera un **video de reporte**. El reporte muestra el esqueleto detectado, el estado de cada momento del ejercicio y mensajes de corrección.

> **¿Por qué video grabado y no tiempo real?** Mientras se hace el ejercicio es difícil mirar una pantalla. Al analizar el video después, se puede revisar la retroalimentación con calma y se procesan todos los fotogramas sin apuro. MediaPipe también permite el análisis en vivo, pero queda como trabajo futuro.

El proyecto trabaja desde dos ángulos que se complementan. La **matemática biomecánica** convierte los puntos del cuerpo en ángulos, razones y desniveles con sentido clínico. La **visión computarizada con segmentación de datos** aprende de videos separados por tipo de ejecución. Más que un producto terminado, el repositorio sirve como guía de cómo construir un sistema de este tipo.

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
| `crear_dataset_v2.py`, `entrenar_modelo_v2.py`, `sistema_final_v2.py` | Versión 2, posterior a la tesis. Ver [Versión 2](#versión-2-posterior-a-la-tesis). |
| `dataset_sentadilla_v2.csv` | Atributos de la versión 2, solo de los fotogramas dentro de cada repetición. |
| `requirements.txt` | Versiones de las librerías con que se probó el sistema. |

Estos archivos **no se incluyen** en el repositorio (ver `.gitignore`):

- Los videos del dataset: pesan cerca de 2,6 GB y muestran el rostro de personas.
- El modelo entrenado `modelo_sentadilla_angulos.pkl` (unos 98 MB): se genera con `entrenar_modelo.py`. Lo mismo vale para `modelo_sentadilla_v2.pkl`, que genera `entrenar_modelo_v2.py`.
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

- Cámara **de lado o en diagonal** a la persona, como en la mayoría de los videos del dataset. En ellos, el celular estaba sobre una mesa baja, inclinado hacia arriba, a unos 2 a 3 metros. De frente también funciona, pero el modelo vio pocos videos grabados así.
- Cuerpo completo visible, de cabeza a pies, y **una sola persona** en el cuadro.
- Buena iluminación y ropa que deje ver la posición de las rodillas.
- Formato vertical. El programa gira 90° todo video que se lea más ancho que alto, porque algunos celulares guardan de costado los videos verticales. Por eso, un video grabado con el celular en horizontal quedaría girado.
- Empieza de pie, haz las repeticiones y termina de pie. La versión 2 usa esos momentos de pie para calibrarse.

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

- Evalúa un solo ejercicio (sentadilla), con la cámara de lado o en diagonal y una persona por cuadro.
- En los videos del dataset aparecen solo dos personas. Para ampliar el dataset se duplicaron algunos videos; lo ideal es aumentar los datos transformando cada video (por ejemplo, invirtiéndolo horizontalmente o difuminándolo), de modo que cada versión aporte una ejecución distinta a su clase.
- `crear_dataset.py` no gira los videos horizontales.
- En `sistema_final.py`, el filtro de ángulos para valgo y varo usa el ángulo de flexión de la rodilla, que durante el descenso no llega a 175°. Por eso el programa nunca muestra «RODILLAS ADENTRO».
- La división entre entrenamiento y prueba se hizo por fotograma. Por eso, fotogramas casi idénticos de un mismo video pueden quedar en ambos conjuntos, y las métricas pueden ser optimistas frente a personas nuevas.
- El siguiente paso es validar separando por video y por persona (por ejemplo, con `GroupKFold`) y ampliar el dataset.

## Versión 2 (posterior a la tesis)

La versión entregada con la tesis (`crear_dataset.py`, `entrenar_modelo.py` y `sistema_final.py`) se mantiene sin cambios. La versión 2 mejora el sistema aplicando la misma guía: matemática biomecánica más visión computarizada con segmentación de datos.

### Qué cambia

**Matemática biomecánica**

- Cada medida se calibra con la postura de pie de la misma persona, tomada del propio video. Así deja de depender de la distancia a la cámara y de la contextura.
- El ángulo de rodilla se calcula con las coordenadas 3D en metros que entrega MediaPipe (`pose_world_landmarks`).
- Para valgo y varo se mide el desvío de cada rodilla respecto de la línea entre cadera y tobillo. El filtro de ángulos que bloqueaba el varo ya no existe.
- La inclinación del torso se mide respecto de la postura de pie. Se suman medidas de profundidad (altura de la cadera sobre las rodillas) y de simetría (desnivel de cadera, hombros y rodillas, y desplazamiento lateral).

**Datos y visión computarizada**

- Los videos duplicados se procesan una sola vez (se reconocen por su huella MD5).
- Los videos que se leen horizontales se giran igual que en el programa, también al crear el dataset.
- Cada video se segmenta en repeticiones. Una repetición empieza cuando las rodillas se doblan más de 25° respecto de la postura de pie.
- El modelo se entrena solo con los fotogramas de las repeticiones y entrega un veredicto por repetición: el promedio de sus probabilidades.
- La validación separa los datos por video (`StratifiedGroupKFold`, 5 grupos).

### Cómo usarla

```powershell
python crear_dataset_v2.py
python entrenar_modelo_v2.py
python sistema_final_v2.py
```

- `crear_dataset_v2.py` necesita la carpeta `dataset_videos/` y tarda unos 15 minutos. Genera `dataset_sentadilla_v2.csv`, que ya viene en el repositorio, así que este paso es opcional.
- `entrenar_modelo_v2.py` muestra la validación por video, el reporte por clase y la matriz de confusión por repetición, y guarda `modelo_sentadilla_v2.pkl`. **Cierra la ventana del gráfico para que el script termine.**
- `sistema_final_v2.py` analiza `video_usuario.mp4` en dos pasadas. Primero detecta el cuerpo en todo el video; después calibra, separa las repeticiones, clasifica cada una y dibuja el reporte en `reporte_correccion_v2.mp4`. En la consola muestra el veredicto de cada repetición.

En el reporte de la versión 2, el veredicto se mantiene durante toda la repetición y el panel superior muestra su número (`REP. 1`, `REP. 2`, …). Fuera de las repeticiones, el estado es *neutral*.

### Límites de la versión 2

- «Falta de profundidad» y «varo» son las clases que más cuesta reconocer, y también las que tienen menos videos distintos (13 y 18). En varios videos de falta de profundidad, la cadera baja casi tanto como en una sentadilla correcta, así que la diferencia es sutil.
- En los datos siguen apareciendo solo dos personas. Separar por video no reemplaza una validación con personas nuevas.
- Necesita el video completo y momentos de pie al inicio o al final, así que no sirve para análisis en vivo.
- En dos videos de valgo no se detecta ninguna repetición, así que quedan fuera del dataset.

## Créditos

- Autor: Pablo Ruiz.
- Trabajo de Título: *Sistema de corrección postural asistido por visión computarizada e inteligencia artificial integrado a aplicación móvil*.
- El modelo de pose es MediaPipe PoseLandmarker de Google, con licencia Apache 2.0.
