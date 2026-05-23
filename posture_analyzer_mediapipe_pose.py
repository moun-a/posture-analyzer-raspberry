#!/usr/bin/env python3
"""
Posture Analyzer v4.2 - Coach Sportif Temps Réel + SQLite3 Logging
Raspberry Pi 4 + MediaPipe (Conda Python 3.11) + Flask
"""

import cv2
import numpy as np
import time
import threading
import queue
import math
import sqlite3
from flask import Flask, Response, jsonify

# URL de ton application IP Webcam
IP_WEBCAM_URL = "http://10.207.91.158:8080/video"
DB_FILE = "posture_logs.db"

import mediapipe as mp

# === CONFIGURATION DU COACHING ===
ANGLE_TOLERANCE = 15.0  # Tolérance en degrés

# Dictionnaire des articulations MediaPipe utiles pour le sport
REFERENCE_ANGLES = {
    'squat': {
        'Hanche-Genou-Cheville (D)': (24, 26, 28, 90.0),
        'Hanche-Genou-Cheville (G)': (23, 25, 27, 90.0)
    },
    'flexion_bras': {
        'Epaule-Coude-Poignet (D)': (12, 14, 16, 45.0),
        'Epaule-Coude-Poignet (G)': (11, 13, 15, 45.0)
    }
}

def init_db():
    """Crée la base de données et la table de logs si elles n'existent pas."""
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
    print("[SQLite] Base de données initialisée de manière conforme.")

class IPCamera:
    def __init__(self, url):
        self.url = url
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=2)
        self.running = False
        self.frame_count = 0

    def connect(self, max_retries=5):
        for i in range(max_retries):
            print(f"[Caméra] Tentative {i+1}/{max_retries}...")
            self.cap = cv2.VideoCapture(self.url)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            time.sleep(2)
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    print("Caméra connectée !")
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
                else: time.sleep(0.01)
            else: time.sleep(0.1)

    def get_frame(self):
        try: return self.frame_queue.get_nowait()
        except queue.Empty: return None

class Pipeline:
    def __init__(self):
        self.camera = IPCamera(IP_WEBCAM_URL)
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.fps = 0
        self.inference_time_ms = 0
        self.movement = 'squat'
        self.latest_angles = {}
        self.latest_alerts = []

        # Queue et Thread dédiés pour SQLite (Évite les blocages I/O du flux principal)
        self.log_queue = queue.Queue()
        self.logging_running = True
        threading.Thread(target=self._logging_loop, daemon=True).start()

    def start(self):
        if not self.camera.connect():
            raise Exception("Impossible de connecter la caméra")
        self.camera.start()

    def _logging_loop(self):
        """Boucle tâche de fond : insère les données dans SQLite sans figer la vidéo."""
        while self.logging_running:
            try:
                # Attend des données de log (timeout pour ne pas bloquer à l'arrêt)
                log_data = self.log_queue.get(timeout=1)
                conn = sqlite3.connect(DB_FILE)
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO pose_logs (movement, joint_name, measured_angle, target_angle, status)
                    VALUES (?, ?, ?, ?, ?)
                ''', log_data)
                conn.commit()
                conn.close()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[SQLite Error] {e}")

    @staticmethod
    def calculate_angle(p1, p2, p3):
        """Calcule l'angle en p2 formé par p1-p2-p3 (en degrés)"""
        if p1 is None or p2 is None or p3 is None: return None
        a, b, c = np.array(p1), np.array(p2), np.array(p3)
        ba, bc = a - b, c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return math.degrees(math.acos(np.clip(cosine_angle, -1.0, 1.0)))

    def process(self):
        frame = self.camera.get_frame()
        if frame is None: return None

        frame = cv2.resize(frame, (480, int(frame.shape[0] * (480 / frame.shape[1]))))
        h, w, _ = frame.shape
        
        start_time = time.time()
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        self.inference_time_ms = (time.time() - start_time) * 1000
        
        self.latest_angles = {}
        self.latest_alerts = []

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            current_refs = REFERENCE_ANGLES.get(self.movement, {})
            
            for joint_name, (kp1, kp2, kp3, target_angle) in current_refs.items():
                if landmarks[kp1].visibility > 0.5 and landmarks[kp2].visibility > 0.5 and landmarks[kp3].visibility > 0.5:
                    p1 = (int(landmarks[kp1].x * w), int(landmarks[kp1].y * h))
                    p2 = (int(landmarks[kp2].x * w), int(landmarks[kp2].y * h))
                    p3 = (int(landmarks[kp3].x * w), int(landmarks[kp3].y * h))
                    
                    angle = self.calculate_angle(p1, p2, p3)
                    if angle is not None:
                        self.latest_angles[joint_name] = round(angle, 1)
                        
                        diff = abs(angle - target_angle)
                        if diff > ANGLE_TOLERANCE:
                            self.latest_alerts.append(joint_name)
                            color_line = (0, 0, 255)  # Rouge
                            status = "ALERTE"
                        else:
                            color_line = (0, 255, 0)  # Vert
                            status = "OK"
                        
                        # Envoi asynchrone vers la file d'attente SQLite
                        self.log_queue.put((self.movement, joint_name, round(angle, 1), target_angle, status))
                        
                        # Rendu visuel
                        for p in [p1, p2, p3]:
                            cv2.circle(frame, p, 5, (0, 255, 255), -1)
                        cv2.line(frame, p1, p2, color_line, 2)
                        cv2.line(frame, p2, p3, color_line, 2)
                        cv2.putText(frame, f"{int(angle)}deg", (p2[0]+10, p2[1]), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        self.fps = 1.0 / (time.time() - start_time + 0.001)
        
        cv2.putText(frame, f"COACH SPORTIF - {self.movement.upper()}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        cv2.putText(frame, f"Inference: {self.inference_time_ms:.0f}ms | FPS: {self.fps:.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        y_offset = 80
        for joint, angle in self.latest_angles.items():
            status = "[!] " if joint in self.latest_alerts else ""
            color_text = (0, 0, 255) if joint in self.latest_alerts else (200, 200, 200)
            cv2.putText(frame, f"{status}{joint}: {angle} deg", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_text, 1)
            y_offset += 20

        if self.latest_alerts:
            cv2.putText(frame, "CORRIGEZ VOTRE POSITION !", 
                        (frame.shape[1]//2 - 120, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return frame

    def stop(self):
        self.logging_running = False
        self.camera.stop()

app = Flask(__name__)
pipeline = None

@app.route('/')
def video_feed():
    def generate():
        while True:
            frame = pipeline.process()
            if frame is not None:
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                yield (b'--frame\r\n' + b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.03)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    return jsonify({
        'fps': round(pipeline.fps, 1),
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
    init_db()  # Lancement SQLite au démarrage
    pipeline = Pipeline()
    pipeline.start()
    print("\nCoach Sportif en ligne : http://192.168.209.60:5000\n")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
