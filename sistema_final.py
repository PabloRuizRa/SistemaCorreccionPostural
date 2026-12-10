import cv2
import numpy as np
import pickle
import pandas as pd
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

# ===========================================================
# 1. MOTOR GEOMÉTRICO 3D Y CONFIGURACIÓN MEDIA-PIPE
# ===========================================================
def calcular_angulo_3d(a, b, c):
    """Calcula el ángulo en el espacio 3D usando vectores"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    vector_ba = a - b
    vector_bc = c - b
    cos_angulo = np.dot(vector_ba, vector_bc) / (np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc))
    cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angulo))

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
VIDEO_SALIDA = "reporte_correccion.mp4"
MODEL_PATH = 'pose_landmarker_full.task'

if not os.path.exists('modelo_sentadilla_angulos.pkl'):
    print("ERROR: Entrena el modelo primero ejecutando entrenar_modelo.py.")
    exit()

with open('modelo_sentadilla_angulos.pkl', 'rb') as f:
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
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
out = cv2.VideoWriter(VIDEO_SALIDA, cv2.VideoWriter_fourcc(*'mp4v'), int(cap.get(cv2.CAP_PROP_FPS)), (ancho, alto))

# Variables de Estado Global y Configuración de Umbrales
clase_mostrada = "neutral"
probabilidad_mostrada = 0.0
mensajes_alerta = []
memoria_probabilidades = deque(maxlen=7) # Memoria temporal (7 frames) para evitar parpadeos

# UMBRAL DE PRODUCCIÓN: Con un dataset equilibrado, usamos un estándar del 45% para validaciones multi-clase
UMBRAL_DETECCION = 0.7 

# ===========================================================
# 3. BUCLE PRINCIPAL DE PROCESAMIENTO DE VIDEO
# ===========================================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    if necesita_rotacion: 
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    results = detector.detect(mp_image)
    image = frame.copy()

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        
        # Extracción y Desnormalización (Escalado a Píxeles Reales)
        hombro_izq = [landmarks[11].x * ancho, landmarks[11].y * alto, landmarks[11].z * ancho]
        cadera_izq = [landmarks[23].x * ancho, landmarks[23].y * alto, landmarks[23].z * ancho]
        rodilla_izq = [landmarks[25].x * ancho, landmarks[25].y * alto, landmarks[25].z * ancho]
        tobillo_izq = [landmarks[27].x * ancho, landmarks[27].y * alto, landmarks[27].z * ancho]
        cadera_der = [landmarks[24].x * ancho, landmarks[24].y * alto, landmarks[24].z * ancho]
        rodilla_der = [landmarks[26].x * ancho, landmarks[26].y * alto, landmarks[26].z * ancho]
        tobillo_der = [landmarks[28].x * ancho, landmarks[28].y * alto, landmarks[28].z * ancho]
        punto_vertical = [cadera_izq[0], cadera_izq[1] - 100, cadera_izq[2]]

        # Cálculo de características base
        ang_rodilla_izq = calcular_angulo_3d(cadera_izq, rodilla_izq, tobillo_izq)
        ang_rodilla_der = calcular_angulo_3d(cadera_der, rodilla_der, tobillo_der)
        
        # Cálculo Clínico (Eje Femorotibial)
        ang_anat_izq = calcular_angulo_3d(cadera_izq, rodilla_izq, tobillo_izq)
        ang_promedio = (ang_anat_izq + calcular_angulo_3d(cadera_der, rodilla_der, tobillo_der)) / 2
        
        # Preparación del vector de características para la IA
        X = pd.DataFrame([[
            ang_rodilla_izq, 
            ang_rodilla_der, 
            calcular_angulo_3d(hombro_izq, cadera_izq, punto_vertical), 
            abs(rodilla_izq[0] - rodilla_der[0]) / (abs(tobillo_izq[0] - tobillo_der[0]) + 0.0001), 
            abs(cadera_izq[1] - cadera_der[1]) / (np.linalg.norm(np.array(cadera_izq) - np.array(cadera_der)) + 0.0001), 
            abs(ang_rodilla_izq - ang_rodilla_der)
        ]], columns=['ang_rodilla_izq', 'ang_rodilla_der', 'inclinacion_torso', 'ratio_alineacion_rodillas', 'desnivel_cadera', 'dif_flexion_rodillas'])
        
        # ===========================================================
        # 4. SISTEMA HÍBRIDO (IA + LÓGICA CLÍNICA)
        # ===========================================================
        
        # Regla 1: Bypass de Estado Neutral (Preparación)
        if ang_rodilla_izq > 110 and ang_rodilla_der > 110:
            clase_mostrada, probabilidad_mostrada, mensajes_alerta = "neutral", 1.0, []
            color_esqueleto = (245, 117, 66)
            memoria_probabilidades.clear() # Limpiamos la memoria de suavizado
            
        else:
            # Predicción IA y Suavizado Temporal
            memoria_probabilidades.append(model.predict_proba(X)[0])
            prob_suavizada = np.mean(memoria_probabilidades, axis=0)
            
            errores = []
            prob_correcta = 0.0
            
            for i, prob in enumerate(prob_suavizada):
                clase = model.classes_[i]
                
                if clase == "correcta":
                    prob_correcta = prob
                else:
                    # Usamos el umbral estándar de producción
                    if prob >= UMBRAL_DETECCION:
                        # Regla 2: Veto Clínico Anatómico (Candado de Seguridad)
                        if clase == "varo_rodilla" and ang_promedio < 175: 
                            continue # Ignora la IA: El ángulo real no califica como Varo patológico
                        if clase == "valgo_rodilla" and ang_promedio > 168: 
                            continue # Ignora la IA: El ángulo real no califica como Valgo patológico
                        
                        errores.append(clase)
            
            # Resolución de Salida Final
            if errores:
                color_esqueleto = (0, 0, 255)
                clase_mostrada = "MULTIPLES ERRORES" if len(errores) > 1 else errores[0]
                probabilidad_mostrada = np.max([prob_suavizada[i] for i, c in enumerate(model.classes_) if c in errores])
                
                mensajes_alerta = []
                if "valgo_rodilla" in errores: mensajes_alerta.append("RODILLAS AFUERA")
                if "varo_rodilla" in errores: mensajes_alerta.append("RODILLAS ADENTRO")
                if "falta_profundidad" in errores: mensajes_alerta.append("BAJA MAS")
                if "inclinacion_torso" in errores: mensajes_alerta.append("PECHO ARRIBA")
                if "asimetria" in errores: mensajes_alerta.append("PESO DESIGUAL")
            else:
                color_esqueleto = (50, 205, 50)
                clase_mostrada = "correcta"
                probabilidad_mostrada = prob_correcta if prob_correcta > 0 else np.max(prob_suavizada)
                mensajes_alerta = ["EXCELENTE"]

        # ===========================================================
        # 5. RENDERIZADO DE INTERFAZ GRÁFICA (UI/UX)
        # ===========================================================
        dibujar_esqueleto_mediapipe(image, landmarks, color_esqueleto)
        
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (ancho, 120), (20, 20, 20), -1) # Panel Superior
        
        if mensajes_alerta and "EXCELENTE" not in mensajes_alerta:
            altura_panel_inferior = max(100, len(mensajes_alerta) * 45 + 20)
            cv2.rectangle(overlay, (0, alto - altura_panel_inferior), (ancho, alto), (20, 20, 20), -1) # Panel Inferior Dinámico
            
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Textos de Cabecera
        cv2.putText(image, f"ESTADO: {clase_mostrada.upper()}", (30, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, color_esqueleto, 2)
        cv2.putText(image, "IA CONFIANZA:", (30, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
        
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