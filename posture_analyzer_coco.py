#!/usr/bin/env python3
"""
Posture Analyzer v5.1 - Version Officielle et Multi-Modèle (Fix)
Stack: OpenCV DNN (MPI/COCO), Flask, SQLite3 Logging, RPi.GPIO
"""

import cv2
import numpy as np
import time
import threading
import queue
import os
import math
import sqlite3
from flask import Flask, Response, jsonify

# Gestion sécurisée des GPIO pour éviter les crashs hors du Raspberry Pi
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("[GPIO] Avertissement: RPi.GPIO introuvable. Mode simulation activé.")

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION GÉNÉRALE
# ═══════════════════════════════════════════════════════════════
IP_WEBCAM_URL = "http://10.207.91.158:8080/video"
DB_FILE = "posture_logs.db"

# Configuration des broches GPIO (Ajuster selon votre câblage)
PIN_LED_RED = 17
PIN_LED_GREEN = 27
PIN_LED_BLUE = 22
PIN_BUZZER = 18

# === TOGGLE MODÈLE ICI ===
MODEL_TYPE = 'coco'  # <--- Tu peux mettre 'mpi' ou 'coco' librement désormais !

IN_WIDTH = 256
IN_HEIGHT = 256
CONFIDENCE_THRESHOLD = 0.1
ANGLE_TOLERANCE = 15.0
SKIP_FRAMES = 2
MAX_QUEUE_SIZE = 2

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION SPÉCIFIQUE DES SQUELETTES (MPI vs COCO)
# ═══════════════════════════════════════════════════════════════

if MODEL_TYPE == 'mpi':
    POSE_PAIRS = [
        [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7],
        [1, 14], [14, 8], [14, 11], [8, 9], [9, 10], [11, 12], [12, 13],
        [1, 0], [0, 14]
    ]
    N_POINTS = 15
    PROTO_FILE = "./pose/mpi/pose_deploy_linevec_faster_4_stages.prototxt"
    WEIGHTS_FILE = "./pose/mpi/pose_iter_160000.caffemodel"
    KP_NAMES = {
        0: "Tete", 1: "Cou", 2: "Epaule D", 3: "Coude D", 4: "Poignet D",
        5: "Epaule G", 6: "Coude G", 7: "Poignet G", 8: "Hanche D",
        9: "Genou D", 10: "Cheville D", 11: "Hanche G", 12: "Genou G",
        13: "Cheville G", 14: "Poitrine"
    }
    # Format: (kp1, kp2, kp3, angle_ideal)
    REFERENCE_ANGLES = {
        'squat': [
            (9, 10, 11, 90.0),   # Hanche D - Genou D - Cheville D
            (2, 3, 4, 90.0),     # Épaule D - Coude D - Poignet D
        ],
        'flexion_bras': [
            (2, 3, 4, 45.0),     # Épaule D - Coude D - Poignet D
        ]
    }

else:  # Configuration COCO automatique
    POSE_PAIRS = [
        [1, 0], [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7],
        [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
        [0, 14], [14, 16], [0, 15], [15, 17]
    ]
    N_POINTS = 18
    PROTO_FILE = "./pose/coco/pose_deploy_linevec.prototxt"
    WEIGHTS_FILE = "./pose/coco/pose_iter_440000.caffemodel"
    KP_NAMES = {
        0: "Nez", 1: "Cou", 2: "Epaule D", 3: "Coude D", 4: "Poignet D",
        5: "Epaule G", 6: "Coude G", 7: "Poignet G", 8: "Hanche D",
        9: "Genou D", 10: "Cheville D", 11: "Hanche G", 12: "Genou G",
        13: "Cheville G", 14: "Oeil D", 15: "Oeil G", 16: "Oreille D", 17: "Oreille G"
    }
    # Les indices changent pour COCO (Hanche D=8, Genou D=9, Cheville D=10)
    REFERENCE_ANGLES = {
        'squat': [
            (8, 9, 10, 90.0),   # Hanche D - Genou D - Cheville D
            (2, 3, 4, 90.0),    # Épaule D - Coude D - Poignet D
        ],
        'flexion_bras': [
            (2, 3, 4, 45.0),    # Épaule D - Coude D - Poignet D
        ]
    }

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

# ═══════════════════════════════════════════════════════════════
# INITIALISATIONS (SQLITE & FONCTIONS COMPOSANTS)
# ═══════════════════════════════════════════════════════════════

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS pose_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            movement TEXT,
            joint_name TEXT,
            measured_angle REAL,
            target_angle REAL,
            status TEXT
        )
    ''')
    conn.commit()
    conn.close()
    print("[SQLite] Base de données initialisée.")

def init_hardware():
    if not GPIO_AVAILABLE: return
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    for pin in [PIN_LED_RED, PIN_LED_GREEN, PIN_LED_BLUE, PIN_BUZZER]:
        GPIO.setup(pin, GPIO.OUT)
        GPIO.output(pin, GPIO.LOW)
    print("[GPIO] Matériel configuré.")

def set_hardware_state(status):
    if not GPIO_AVAILABLE: return
    if status == "ALERTE":
        GPIO.output(PIN_LED_RED, GPIO.HIGH)
        GPIO.output(PIN_LED_GREEN, GPIO.LOW)
        GPIO.output(PIN_BUZZER, GPIO.HIGH)
    elif status == "OK":
        GPIO.output(PIN_LED_RED, GPIO.LOW)
        GPIO.output(PIN_LED_GREEN, GPIO.HIGH)
        GPIO.output(PIN_BUZZER, GPIO.LOW)
    else:
        GPIO.output(PIN_LED_RED, GPIO.LOW)
        GPIO.output(PIN_LED_GREEN, GPIO.LOW)
        GPIO.output(PIN_BUZZER, GPIO.LOW)

# ═══════════════════════════════════════════════════════════════
# CLASSE ACQUISITION ET DETECTION DNN
# ═══════════════════════════════════════════════════════════════

class IPCamera:
    def __init__(self, url, maxsize=2):
        self.url = url
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=maxsize)
        self.running = False
        self.frame_count = 0

    def connect(self, max_retries=5):
        for i in range(max_retries):
            self.cap = cv2.VideoCapture(self.url)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            time.sleep(1)
            if self.cap.isOpened():
                return True
            if self.cap: self.cap.release()
            time.sleep(1)
        return False

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    self.frame_count += 1
                    if self.frame_queue.full():
                        try: self.frame_queue.get_nowait()
                        except queue.Empty: pass
                    self.frame_queue.put_nowait(frame)
                else: time.sleep(0.005)
            else: time.sleep(0.1)

    def get_frame(self):
        try: return self.frame_queue.get_nowait()
        except queue.Empty: return None

class PoseDetector:
    def __init__(self, proto_path, weights_path, in_width, in_height):
        self.in_width = in_width
        self.in_height = in_height
        
        # Vérification automatique des fichiers avant le chargement Caffe
        if not os.path.exists(proto_path) or not os.path.exists(weights_path):
            print("\n" + "="*60)
            print(f"ERREUR: Modèles manquants pour le mode {MODEL_TYPE.upper()} !")
            print("Veuillez télécharger les fichiers requis dans votre dossier.")
            print("="*60 + "\n")
            raise FileNotFoundError("Fichiers de poids manquants.")

        self.net = cv2.dnn.readNetFromCaffe(proto_path, weights_path)
        self.n_points = N_POINTS
        self.pose_pairs = POSE_PAIRS

    def detect(self, frame):
        if frame is None: return [], None, 0
        frame_height, frame_width = frame.shape[:2]
        
        inp_blob = cv2.dnn.blobFromImage(
            frame, 1.0 / 255, (self.in_width, self.in_height),
            (0, 0, 0), swapRB=False, crop=False
        )
        self.net.setInput(inp_blob)
        t0 = time.time()
        output = self.net.forward()
        inference_time = time.time() - t0
        
        H = output.shape[2]
        W = output.shape[3]
        
        points = []
        for i in range(self.n_points):
            prob_map = output[0, i, :, :]
            _, prob, _, point = cv2.minMaxLoc(prob_map) # minMaxLoc imposé
            
            x = int((frame_width * point[0]) / W)
            y = int((frame_height * point[1]) / H)
            
            if prob > CONFIDENCE_THRESHOLD:
                points.append((x, y, float(prob)))
                cv2.circle(frame, (x, y), 5, COLORS[i % len(COLORS)], -1)
            else:
                points.append(None)
        
        for pair in self.pose_pairs:
            part_a, part_b = pair[0], pair[1]
            if points[part_a] is not None and points[part_b] is not None:
                cv2.line(frame, (points[part_a][0], points[part_a][1]), 
                         (points[part_b][0], points[part_b][1]), (0, 255, 255), 2)
        
        clean_points = [(p[0], p[1]) if p else None for p in points]
        return clean_points, frame, inference_time

    @staticmethod
    def calculate_angle_arctan2(p1, p2, p3):
        """Calcule l'angle articulaire avec la méthode arctan2 demandée."""
        if p1 is None or p2 is None or p3 is None: return None
        angle1 = np.arctan2(p1[1] - p2[1], p1[0] - p2[0])
        angle2 = np.arctan2(p3[1] - p2[1], p3[0] - p2[0])
        angle = np.abs(angle1 - angle2)
        angle = np.degrees(angle)
        if angle > 180.0:
            angle = 360.0 - angle
        return angle

class CoachingAnalyzer:
    def __init__(self):
        self.current_angles = {}
        self.alerts = []

    def analyze(self, points, movement):
        self.current_angles = {}
        self.alerts = []
        refs = REFERENCE_ANGLES.get(movement, [])
        
        for kp1_idx, kp2_idx, kp3_idx, target_angle in refs:
            if kp1_idx < len(points) and kp2_idx < len(points) and kp3_idx < len(points):
                angle = PoseDetector.calculate_angle_arctan2(
                    points[kp1_idx], points[kp2_idx], points[kp3_idx]
                )
                if angle is not None:
                    joint_label = KP_NAMES.get(kp2_idx, str(kp2_idx))
                    self.current_angles[joint_label] = angle
                    
                    diff = abs(angle - target_angle)
                    status = "ALERTE" if diff > ANGLE_TOLERANCE else "OK"
                    
                    self.alerts.append({
                        'joint': joint_label, 'measured': round(angle, 1),
                        'target': target_angle, 'status': status
                    })
                    
                    try:
                        conn = sqlite3.connect(DB_FILE)
                        cursor = conn.cursor()
                        cursor.execute('''
                            INSERT INTO pose_logs (movement, joint_name, measured_angle, target_angle, status)
                            VALUES (?, ?, ?, ?, ?)
                        ''', (movement, joint_label, round(angle, 1), target_angle, status))
                        conn.commit()
                        conn.close()
                    except Exception as e:
                        print(f"[DB Error] {e}")
                        
        return self.current_angles, self.alerts

class Pipeline:
    def __init__(self):
        self.camera = IPCamera(IP_WEBCAM_URL, maxsize=MAX_QUEUE_SIZE)
        self.detector = PoseDetector(PROTO_FILE, WEIGHTS_FILE, IN_WIDTH, IN_HEIGHT)
        self.analyzer = CoachingAnalyzer()
        
        self.fps = 0
        self.current_points = []
        self.inference_time_ms = 0
        self.frame_skip_counter = 0
        self.movement = 'squat'
        self.latest_alerts = []
        self.latest_angles = {}
        
        self.inference_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.inference_running = False

    def start(self):
        if not self.camera.connect():
            raise Exception("Caméra inaccessible.")
        self.camera.start()
        self.inference_running = True
        threading.Thread(target=self._inference_loop, daemon=True).start()

    def _inference_loop(self):
        while self.inference_running:
            try:
                frame = self.inference_queue.get(timeout=0.5)
                points, annotated, inf_time = self.detector.detect(frame)
                angles, alerts = self.analyzer.analyze(points, self.movement)
                
                global_status = "OK"
                if any(a['status'] == 'ALERTE' for a in alerts):
                    global_status = "ALERTE"
                elif not alerts:
                    global_status = "STANDBY"
                set_hardware_state(global_status)
                
                if not self.result_queue.empty():
                    try: self.result_queue.get_nowait()
                    except queue.Empty: pass
                self.result_queue.put_nowait({
                    'points': points, 'annotated': annotated, 
                    'angles': angles, 'alerts': alerts, 'inference_time': inf_time
                })
            except queue.Empty: continue

    def process(self):
        frame = self.camera.get_frame()
        if frame is None: return None
        
        frame = cv2.resize(frame, (480, int(frame.shape[0] * (480 / frame.shape[1]))))
        self.frame_skip_counter += 1
        
        if self.frame_skip_counter % SKIP_FRAMES == 0:
            if not self.inference_queue.empty():
                try: self.inference_queue.get_nowait()
                except queue.Empty: pass
            self.inference_queue.put_nowait(frame.copy())
        
        try:
            result = self.result_queue.get_nowait()
            self.current_points = result['points']
            self.latest_angles = result['angles']
            self.latest_alerts = result['alerts']
            self.inference_time_ms = result['inference_time'] * 1000
            annotated = result['annotated']
        except queue.Empty:
            annotated = frame.copy()
            
        cv2.putText(annotated, f"COACH OPENPOSE ({MODEL_TYPE.upper()})", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(annotated, f"Inference: {self.inference_time_ms:.0f}ms", (10, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        y_offset = 75
        for alert in self.latest_alerts:
            color = (0, 0, 255) if alert['status'] == "ALERTE" else (0, 255, 0)
            cv2.putText(annotated, f"{alert['joint']}: {alert['measured']}° (Cible: {alert['target']}°)", 
                        (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            y_offset += 20
            
        if any(a['status'] == 'ALERTE' for a in self.latest_alerts):
            cv2.putText(annotated, "CORRIGEZ POSTURE !", (annotated.shape[1]//2 - 80, annotated.shape[0] - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return annotated

    def stop(self):
        self.inference_running = False
        self.camera.stop()
        if GPIO_AVAILABLE: GPIO.cleanup()

# ═══════════════════════════════════════════════════════════════
# SERVEUR WEB FLASK
# ═══════════════════════════════════════════════════════════════
app = Flask(__name__)
pipeline = None

@app.route('/')
def video_feed():
    def generate():
        while True:
            frame = pipeline.process()
            if frame is not None:
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
                yield (b'--frame\r\n' + b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.033)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    return jsonify({
        'inference_time_ms': round(pipeline.inference_time_ms, 1),
        'movement': pipeline.movement,
        'angles': pipeline.latest_angles,
        'alerts': pipeline.latest_alerts
    })

@app.route('/set_movement/<movement>')
def set_movement(movement):
    if movement in REFERENCE_ANGLES:
        pipeline.movement = movement
        return jsonify({'status': 'ok', 'movement': movement})
    return jsonify({'status': 'error', 'message': 'Mouvement inconnu'}), 400

if __name__ == '__main__':
    init_db()
    init_hardware()
    pipeline = Pipeline()
    pipeline.start()
    try:
        app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
