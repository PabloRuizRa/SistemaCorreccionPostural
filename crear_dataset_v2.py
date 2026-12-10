import cv2
import os
import hashlib
import numpy as np
import pandas as pd
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

np.seterr(all='ignore')

# Motor Geométrico 3D
def calcular_angulo_3d(a, b, c):
    vector_ba = a - b
    vector_bc = c - b
    cos_angulo = np.sum(vector_ba * vector_bc, axis=-1) / (np.linalg.norm(vector_ba, axis=-1) * np.linalg.norm(vector_bc, axis=-1))
    cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angulo))

def mediana_movil(valores, ventana):
    return pd.Series(valores).rolling(ventana, center=True, min_periods=1).median().to_numpy()

# Señales Biomecánicas por Fotograma
def extraer_senales(puntos, mundo, ancho, alto):
    x, y = puntos[:, :, 0] * ancho, puntos[:, :, 1] * alto
    punto = lambda i: np.stack([x[:, i], y[:, i]], axis=1)
    hombro_izq, hombro_der = punto(11), punto(12)
    cadera_izq, cadera_der = punto(23), punto(24)
    rodilla_izq, rodilla_der = punto(25), punto(26)
    tobillo_izq, tobillo_der = punto(27), punto(28)
    centro_hombros, centro_caderas = (hombro_izq + hombro_der) / 2, (cadera_izq + cadera_der) / 2
    centro_rodillas, centro_tobillos = (rodilla_izq + rodilla_der) / 2, (tobillo_izq + tobillo_der) / 2

    ang_rodilla_izq = calcular_angulo_3d(mundo[:, 23], mundo[:, 25], mundo[:, 27])
    ang_rodilla_der = calcular_angulo_3d(mundo[:, 24], mundo[:, 26], mundo[:, 28])
    vector_torso = (mundo[:, 11] + mundo[:, 12]) / 2 - (mundo[:, 23] + mundo[:, 24]) / 2

    ancho_caderas = np.linalg.norm(cadera_izq - cadera_der, axis=1) + 1e-6
    ancho_hombros = np.linalg.norm(hombro_izq - hombro_der, axis=1) + 1e-6
    separacion_tobillos = np.abs(tobillo_izq[:, 0] - tobillo_der[:, 0]) + 1e-6
    separacion_rodillas = np.abs(rodilla_izq[:, 0] - rodilla_der[:, 0])
    largo_pierna = (np.linalg.norm(cadera_izq - tobillo_izq, axis=1) + np.linalg.norm(cadera_der - tobillo_der, axis=1)) / 2 + 1e-6

    def desvio_rodilla(cadera, rodilla, tobillo):
        avance = (rodilla[:, 1] - cadera[:, 1]) / (tobillo[:, 1] - cadera[:, 1] + 1e-6)
        linea_pierna = cadera[:, 0] + avance * (tobillo[:, 0] - cadera[:, 0])
        return (rodilla[:, 0] - linea_pierna) * np.sign(centro_caderas[:, 0] - cadera[:, 0]) / largo_pierna

    # Desnormalización a píxeles reales
    p3d = np.stack([puntos[:, :, 0] * ancho, puntos[:, :, 1] * alto, puntos[:, :, 2] * ancho], axis=-1)
    vertical_izq, vertical_der = p3d[:, 23].copy(), p3d[:, 24].copy()
    vertical_izq[:, 1] -= 100
    vertical_der[:, 1] -= 100
    inclinacion_3d = (calcular_angulo_3d(p3d[:, 11], p3d[:, 23], vertical_izq) + calcular_angulo_3d(p3d[:, 12], p3d[:, 24], vertical_der)) / 2

    return pd.DataFrame({
        'ang_rodillas': (ang_rodilla_izq + ang_rodilla_der) / 2,
        'dif_flexion_rodillas': np.abs(ang_rodilla_izq - ang_rodilla_der),
        'altura_cadera': centro_rodillas[:, 1] - centro_caderas[:, 1],
        'largo_torso': np.linalg.norm(centro_hombros - centro_caderas, axis=1),
        'torso_x': vector_torso[:, 0], 'torso_y': vector_torso[:, 1], 'torso_z': vector_torso[:, 2],
        'inclinacion_torso_3d': inclinacion_3d,
        'ratio_rodillas_tobillos': separacion_rodillas / separacion_tobillos,
        'ratio_rodillas_caderas': separacion_rodillas / ancho_caderas,
        'desvio_izq': desvio_rodilla(cadera_izq, rodilla_izq, tobillo_izq),
        'desvio_der': desvio_rodilla(cadera_der, rodilla_der, tobillo_der),
        'desnivel_cadera': (cadera_izq[:, 1] - cadera_der[:, 1]) / ancho_caderas,
        'desnivel_hombros': (hombro_izq[:, 1] - hombro_der[:, 1]) / ancho_hombros,
        'desplazamiento_lateral': (centro_caderas[:, 0] - centro_tobillos[:, 0]) / separacion_tobillos,
        'desnivel_rodillas': (rodilla_izq[:, 1] - rodilla_der[:, 1]) / largo_pierna,
    })

# Calibración con la Postura de Pie y Separación de Repeticiones
def calcular_atributos(senales, validos, fps):
    n = len(senales)
    fps = fps if fps and fps > 1 else 30.0
    ventana = max(3, int(round(fps / 6)) | 1)
    angulo = mediana_movil(senales['ang_rodillas'].to_numpy(), ventana)
    validos = validos & np.isfinite(angulo)
    atributos = pd.DataFrame(index=range(n))
    atributos['repeticion'] = -1
    if validos.sum() < 5:
        return atributos

    referencia = np.nanpercentile(angulo[validos], 95)
    de_pie = validos & (angulo > referencia - 10)
    if de_pie.sum() < 3:
        de_pie = validos & (angulo >= np.nanpercentile(angulo[validos], 80))
    base = senales[de_pie].median()

    atributos['ang_rodillas'] = angulo
    atributos['flexion_rodillas'] = referencia - angulo
    atributos['dif_flexion_rodillas'] = senales['dif_flexion_rodillas']
    atributos['altura_cadera'] = senales['altura_cadera'] / (base['altura_cadera'] if abs(base['altura_cadera']) > 1e-6 else 1.0)
    atributos['largo_torso'] = senales['largo_torso'] / base['largo_torso']
    torso_de_pie = np.array([base['torso_x'], base['torso_y'], base['torso_z']])
    torso = senales[['torso_x', 'torso_y', 'torso_z']].to_numpy()
    atributos['inclinacion_torso'] = np.degrees(np.arccos(np.clip(torso @ torso_de_pie / (np.linalg.norm(torso, axis=1) * np.linalg.norm(torso_de_pie) + 1e-9), -1, 1)))
    atributos['inclinacion_torso_3d'] = senales['inclinacion_torso_3d'] - base['inclinacion_torso_3d']
    atributos['ratio_rodillas_tobillos'] = senales['ratio_rodillas_tobillos'] / base['ratio_rodillas_tobillos']
    atributos['ratio_rodillas_caderas'] = senales['ratio_rodillas_caderas'] / base['ratio_rodillas_caderas']
    desvio_izq = senales['desvio_izq'] - base['desvio_izq']
    desvio_der = senales['desvio_der'] - base['desvio_der']
    atributos['desvio_rodillas'] = (desvio_izq + desvio_der) / 2
    atributos['desvio_rodilla_min'] = np.minimum(desvio_izq, desvio_der)
    atributos['desvio_rodilla_max'] = np.maximum(desvio_izq, desvio_der)
    for columna in ['desnivel_cadera', 'desnivel_hombros', 'desplazamiento_lateral', 'desnivel_rodillas']:
        atributos[columna] = (senales[columna] - base[columna]).abs()

    # Detección de repeticiones
    en_repeticion = validos & (angulo < referencia - 25.0)
    repeticion = np.full(n, -1)
    i, actual = 0, 0
    while i < n:
        if en_repeticion[i]:
            j = i
            while j < n and (en_repeticion[j] or (not validos[j] and j + 1 < n and en_repeticion[min(j + 1, n - 1)])):
                j += 1
            if j - i >= max(6, int(fps * 0.25)):
                repeticion[i:j] = actual
                actual += 1
            i = j
        else:
            i += 1
    atributos['repeticion'] = repeticion
    return atributos

def huella_archivo(ruta):
    huella = hashlib.md5()
    with open(ruta, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            huella.update(bloque)
    return huella.hexdigest()

# Descarga del modelo
MODEL_PATH = 'pose_landmarker_full.task'
if not os.path.exists(MODEL_PATH):
    print("Descargando modelo oficial de MediaPipe Tasks...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

NOMBRE_DATASET = 'dataset_sentadilla_v2.csv'
CARPETA_RAIZ = 'dataset_videos'

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(base_options=base_options, output_segmentation_masks=False, min_pose_detection_confidence=0.5)
detector = vision.PoseLandmarker.create_from_options(options)

if not os.path.exists(CARPETA_RAIZ):
    print(f"Crea la carpeta '{CARPETA_RAIZ}' con los videos.")
    exit()

tablas = []
huellas_vistas = set()
copias_omitidas = 0

for carpeta_clase in sorted(os.listdir(CARPETA_RAIZ)):
    ruta_carpeta = os.path.join(CARPETA_RAIZ, carpeta_clase)
    if not os.path.isdir(ruta_carpeta): continue

    print(f"Procesando clase: {carpeta_clase}...")
    for nombre_video in sorted(os.listdir(ruta_carpeta)):
        if not nombre_video.lower().endswith(('.mp4', '.avi', '.mov')): continue

        # Omitir copias exactas del mismo video
        ruta_video = os.path.join(ruta_carpeta, nombre_video)
        huella = huella_archivo(ruta_video)
        if huella in huellas_vistas:
            copias_omitidas += 1
            continue
        huellas_vistas.add(huella)

        cap = cv2.VideoCapture(ruta_video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        puntos, mundo = [], []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # Orientación vertical (igual que sistema_final.py)
            if frame.shape[1] > frame.shape[0]:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            alto, ancho, _ = frame.shape
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            results = detector.detect(mp_image)

            if results.pose_landmarks:
                puntos.append([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks[0]])
                mundo.append([[lm.x, lm.y, lm.z] for lm in results.pose_world_landmarks[0]])
            else:
                puntos.append(np.full((33, 4), np.nan))
                mundo.append(np.full((33, 3), np.nan))
        cap.release()
        if not puntos: continue

        puntos, mundo = np.array(puntos, dtype=float), np.array(mundo, dtype=float)
        validos = ~np.isnan(puntos[:, 0, 0])
        atributos = calcular_atributos(extraer_senales(puntos, mundo, ancho, alto), validos, fps)
        atributos['fotograma'] = np.arange(len(atributos))
        atributos = atributos[(atributos['repeticion'] >= 0) & validos]
        atributos.insert(0, 'video', f"{carpeta_clase}/{nombre_video}")
        atributos.insert(0, 'clase', carpeta_clase)
        tablas.append(atributos)
        print(f"   {nombre_video}: {atributos['repeticion'].nunique()} repeticiones, {len(atributos)} fotogramas")

dataset = pd.concat(tablas, ignore_index=True)
columnas_id = ['clase', 'video', 'repeticion', 'fotograma']
dataset = dataset[columnas_id + [c for c in dataset.columns if c not in columnas_id]]
dataset.to_csv(NOMBRE_DATASET, index=False)

print(f"\n¡Dataset v2 generado: {len(dataset)} fotogramas de {dataset['video'].nunique()} videos únicos ({copias_omitidas} copias exactas omitidas)!")
