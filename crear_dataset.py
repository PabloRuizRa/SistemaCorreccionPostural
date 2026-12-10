import cv2
import csv
import os
import numpy as np
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Motor Geométrico 3D
def calcular_angulo_3d(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    vector_ba = a - b
    vector_bc = c - b
    cos_angulo = np.dot(vector_ba, vector_bc) / (np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc))
    cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angulo))

# Descarga del modelo
MODEL_PATH = 'pose_landmarker_full.task'
if not os.path.exists(MODEL_PATH):
    print("Descargando modelo oficial de MediaPipe Tasks...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

NOMBRE_DATASET = 'dataset_angulos_sentadilla.csv'
CARPETA_RAIZ = 'dataset_videos'
header = ['clase', 'ang_rodilla_izq', 'ang_rodilla_der', 'inclinacion_torso', 'ratio_alineacion_rodillas', 'desnivel_cadera', 'dif_flexion_rodillas']

with open(NOMBRE_DATASET, mode='w', newline='') as f:
    csv.writer(f).writerow(header)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(base_options=base_options, output_segmentation_masks=False, min_pose_detection_confidence=0.5)
detector = vision.PoseLandmarker.create_from_options(options)

if not os.path.exists(CARPETA_RAIZ):
    print(f"Crea la carpeta '{CARPETA_RAIZ}' con los videos.")
    exit()

for carpeta_clase in os.listdir(CARPETA_RAIZ):
    ruta_carpeta = os.path.join(CARPETA_RAIZ, carpeta_clase)
    if not os.path.isdir(ruta_carpeta): continue
    
    print(f"Procesando clase: {carpeta_clase}...")
    for nombre_video in os.listdir(ruta_carpeta):
        if not nombre_video.lower().endswith(('.mp4', '.avi', '.mov')): continue
        
        cap = cv2.VideoCapture(os.path.join(ruta_carpeta, nombre_video))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            alto, ancho, _ = frame.shape
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = detector.detect(mp_image)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks[0]
                
                # Desnormalización a píxeles reales
                hombro_izq = [landmarks[11].x * ancho, landmarks[11].y * alto, landmarks[11].z * ancho]
                cadera_izq = [landmarks[23].x * ancho, landmarks[23].y * alto, landmarks[23].z * ancho]
                rodilla_izq = [landmarks[25].x * ancho, landmarks[25].y * alto, landmarks[25].z * ancho]
                tobillo_izq = [landmarks[27].x * ancho, landmarks[27].y * alto, landmarks[27].z * ancho]
                
                cadera_der = [landmarks[24].x * ancho, landmarks[24].y * alto, landmarks[24].z * ancho]
                rodilla_der = [landmarks[26].x * ancho, landmarks[26].y * alto, landmarks[26].z * ancho]
                tobillo_der = [landmarks[28].x * ancho, landmarks[28].y * alto, landmarks[28].z * ancho]

                punto_vertical = [cadera_izq[0], cadera_izq[1] - 100, cadera_izq[2]]

                # Cálculos e Ingeniería de Atributos
                ang_rodilla_izq = calcular_angulo_3d(cadera_izq, rodilla_izq, tobillo_izq)
                ang_rodilla_der = calcular_angulo_3d(cadera_der, rodilla_der, tobillo_der)
                inclinacion_torso = calcular_angulo_3d(hombro_izq, cadera_izq, punto_vertical)
                ratio_alineacion_rodillas = abs(rodilla_izq[0] - rodilla_der[0]) / (abs(tobillo_izq[0] - tobillo_der[0]) + 0.0001)
                
                # Desnivel normalizado por longitud de cadera (Invariante a distancia)
                distancia_caderas = np.linalg.norm(np.array(cadera_izq) - np.array(cadera_der)) + 0.0001
                desnivel_cadera = abs(cadera_izq[1] - cadera_der[1]) / distancia_caderas
                
                dif_flexion_rodillas = abs(ang_rodilla_izq - ang_rodilla_der)

                row = [carpeta_clase, ang_rodilla_izq, ang_rodilla_der, inclinacion_torso, ratio_alineacion_rodillas, desnivel_cadera, dif_flexion_rodillas]
                with open(NOMBRE_DATASET, mode='a', newline='') as f:
                    csv.writer(f).writerow(row)
        cap.release()

print("\n¡Dataset generado exitosamente con escalado en píxeles!")