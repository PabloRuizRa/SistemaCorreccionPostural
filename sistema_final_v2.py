import cv2
import numpy as np
import pickle
import pandas as pd
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

np.seterr(all='ignore')

# ===========================================================
# 1. MOTOR GEOMÉTRICO 3D Y CONFIGURACIÓN MEDIA-PIPE
# ===========================================================
def calcular_angulo_3d(a, b, c):
    """Calcula el ángulo en el espacio 3D usando vectores"""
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

MEDIAPIPE_POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 31), (28, 32), (27, 29), (28, 30), (29, 31), (30, 32)
]

def dibujar_esqueleto_mediapipe(imagen, landmarks, color):
    """Renderiza el esqueleto con sombras de alto contraste (Drop Shadow)"""
    alto, ancho, _ = imagen.shape
    for conexion in MEDIAPIPE_POSE_CONNECTIONS:
        p1, p2 = conexion
        lm1, lm2 = landmarks[p1], landmarks[p2]
        if lm1.visibility > 0.4 and lm2.visibility > 0.4:
            pt1 = (int(lm1.x * ancho), int(lm1.y * alto))
            pt2 = (int(lm2.x * ancho), int(lm2.y * alto))
            cv2.line(imagen, pt1, pt2, (0, 0, 0), 5) # Sombra
            cv2.line(imagen, pt1, pt2, color, 3)     # Trazo principal

    for lm in landmarks:
        if lm.visibility > 0.4:
            pt = (int(lm.x * ancho), int(lm.y * alto))
            cv2.circle(imagen, pt, 5, (255, 255, 255), -1)
            cv2.circle(imagen, pt, 6, color, 2)

# ===========================================================
# 2. INICIALIZACIÓN DEL SISTEMA
# ===========================================================
VIDEO_ENTRADA = "video_usuario.mp4"
VIDEO_SALIDA = "reporte_correccion_v2.mp4"
MODEL_PATH = 'pose_landmarker_full.task'

if not os.path.exists('modelo_sentadilla_v2.pkl'):
    print("ERROR: Entrena el modelo primero ejecutando entrenar_modelo_v2.py.")
    exit()

with open('modelo_sentadilla_v2.pkl', 'rb') as f:
    model = pickle.load(f)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(base_options=base_options, min_pose_detection_confidence=0.5)
detector = vision.PoseLandmarker.create_from_options(options)

cap = cv2.VideoCapture(VIDEO_ENTRADA)
ret, first_frame = cap.read()
if not ret:
    print("Error leyendo el video.")
    exit()

necesita_rotacion = first_frame.shape[1] > first_frame.shape[0]
alto, ancho = (first_frame.shape[1], first_frame.shape[0]) if necesita_rotacion else (first_frame.shape[0], first_frame.shape[1])
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

MENSAJES_ALERTA = {
    "valgo_rodilla": "RODILLAS AFUERA",
    "varo_rodilla": "RODILLAS ADENTRO",
    "falta_profundidad": "BAJA MAS",
    "inclinacion_torso": "PECHO ARRIBA",
    "asimetria": "PESO DESIGUAL",
}

# ===========================================================
# 3. PRIMERA PASADA: DETECCIÓN DEL CUERPO EN TODO EL VIDEO
# ===========================================================
print("--- PRIMERA PASADA: DETECTANDO EL CUERPO EN CADA FOTOGRAMA ---")
landmarks_video, puntos, mundo = [], [], []
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    if necesita_rotacion:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    results = detector.detect(mp_image)

    if results.pose_landmarks:
        landmarks_video.append(results.pose_landmarks[0])
        puntos.append([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks[0]])
        mundo.append([[lm.x, lm.y, lm.z] for lm in results.pose_world_landmarks[0]])
    else:
        landmarks_video.append(None)
        puntos.append(np.full((33, 4), np.nan))
        mundo.append(np.full((33, 3), np.nan))
cap.release()

puntos, mundo = np.array(puntos, dtype=float), np.array(mundo, dtype=float)
validos = ~np.isnan(puntos[:, 0, 0])
print(f"Fotogramas leídos: {len(puntos)} | Con cuerpo detectado: {validos.sum()}")

# ===========================================================
# 4. ANÁLISIS POR REPETICIÓN (CALIBRACIÓN + IA)
# ===========================================================
atributos = calcular_atributos(extraer_senales(puntos, mundo, ancho, alto), validos, fps)
veredictos = {}

print("\n--- RESULTADO POR REPETICIÓN ---")
for rep in range(atributos['repeticion'].max() + 1):
    fotogramas = (atributos['repeticion'] == rep).to_numpy() & validos
    prob_promedio = model.predict_proba(atributos.loc[fotogramas, model.feature_names_in_]).mean(axis=0)
    veredictos[rep] = (model.classes_[np.argmax(prob_promedio)], np.max(prob_promedio))
    print(f"Repetición {rep + 1}: {veredictos[rep][0].upper()} (confianza {veredictos[rep][1]:.0%})")

if veredictos:
    correctas = sum(clase == "correcta" for clase, _ in veredictos.values())
    print(f"Repeticiones correctas: {correctas} de {len(veredictos)}")
else:
    print("No se detectaron repeticiones de sentadilla en el video.")

# ===========================================================
# 5. SEGUNDA PASADA: RENDERIZADO DE INTERFAZ GRÁFICA (UI/UX)
# ===========================================================
cap = cv2.VideoCapture(VIDEO_ENTRADA)
out = cv2.VideoWriter(VIDEO_SALIDA, cv2.VideoWriter_fourcc(*'mp4v'), int(fps), (ancho, alto))

for t in range(len(puntos)):
    ret, frame = cap.read()
    if not ret: break

    if necesita_rotacion:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    image = frame.copy()
    rep = atributos['repeticion'].iat[t]

    if rep < 0:
        clase_mostrada, probabilidad_mostrada, mensajes_alerta = "neutral", 1.0, []
        color_esqueleto = (245, 117, 66)
    elif veredictos[rep][0] == "correcta":
        clase_mostrada, probabilidad_mostrada = veredictos[rep]
        color_esqueleto = (50, 205, 50)
        mensajes_alerta = ["EXCELENTE"]
    else:
        clase_mostrada, probabilidad_mostrada = veredictos[rep]
        color_esqueleto = (0, 0, 255)
        mensajes_alerta = [MENSAJES_ALERTA[clase_mostrada]]

    if landmarks_video[t] is not None:
        dibujar_esqueleto_mediapipe(image, landmarks_video[t], color_esqueleto)

    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (ancho, 120), (20, 20, 20), -1) # Panel Superior

    if mensajes_alerta and "EXCELENTE" not in mensajes_alerta:
        altura_panel_inferior = max(100, len(mensajes_alerta) * 45 + 20)
        cv2.rectangle(overlay, (0, alto - altura_panel_inferior), (ancho, alto), (20, 20, 20), -1) # Panel Inferior Dinámico

    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)

    # Textos de Cabecera
    cv2.putText(image, f"ESTADO: {clase_mostrada.upper()}", (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, color_esqueleto, 2)
    cv2.putText(image, "IA CONFIANZA:", (30, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
    if rep >= 0:
        cv2.putText(image, f"REP. {rep + 1}", (ancho - 130, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    # Barra de progreso para la confianza
    ancho_barra = int(200 * probabilidad_mostrada)
    cv2.rectangle(image, (250, 80), (450, 100), (80, 80, 80), -1)
    cv2.rectangle(image, (250, 80), (250 + ancho_barra, 100), color_esqueleto, -1)
    cv2.putText(image, f"{int(probabilidad_mostrada*100)}%", (465, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 1)

    # Textos de Alerta con Sombra para Legibilidad
    for i, msg in enumerate(mensajes_alerta):
        y_pos = alto - 40 - (i * 40)
        if msg == "EXCELENTE":
            cv2.putText(image, f"{msg}", (50, y_pos), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,0,0), 4)
            cv2.putText(image, f"{msg}", (50, y_pos), cv2.FONT_HERSHEY_DUPLEX, 1.2, color_esqueleto, 2)
        else:
            cv2.putText(image, f"CORRIGE: {msg}", (50, y_pos), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,0,0), 4)
            cv2.putText(image, f"CORRIGE: {msg}", (50, y_pos), cv2.FONT_HERSHEY_DUPLEX, 1.2, color_esqueleto, 2)

    # Actualización de pantalla y volcado a archivo
    out.write(image)
    cv2.imshow('Procesando Evaluacion Postural', cv2.resize(image, (int(ancho*0.3), int(alto*0.3))))
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Liberación de recursos
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"\n¡LISTO! Video de análisis exportado con éxito en: {VIDEO_SALIDA}")
