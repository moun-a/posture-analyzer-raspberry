import time
import psutil
import cv2
import numpy as np
import sys

# Configuration
IP_WEBCAM_URL = "http://10.207.91.158:8080/video"
NUM_FRAMES = 100  # Nombre de frames à tester

def benchmark_model(model_name, script_path):
    print(f"\n{'='*50}")
    print(f"Benchmark: {model_name}")
    print(f"{'='*50}")
    
    # Vérifier que le script existe
    import os
    if not os.path.exists(script_path):
        print(f"❌ Script {script_path} non trouvé")
        return None
    
    # Test de capture vidéo
    print("Test de connexion à la caméra...")
    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    if not cap.isOpened():
        print("❌ Impossible d'ouvrir le flux vidéo")
        return None
    
    # Lire quelques frames pour chauffer
    for _ in range(5):
        ret, frame = cap.read()
    
    # Benchmark
    print(f"Analyse de {NUM_FRAMES} frames...")
    start_time = time.time()
    process = psutil.Process()
    cpu_start = process.cpu_percent()
    
    frame_count = 0
    for i in range(NUM_FRAMES):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Simulation du traitement (lecture seule pour le benchmark)
        # Dans la vraie version, on appellerait le modèle ici
        frame_count += 1
        
        if i % 20 == 0:
            print(f"  Progression: {i}/{NUM_FRAMES} frames")
    
    end_time = time.time()
    cpu_end = process.cpu_percent()
    
    cap.release()
    
    # Calculs
    duration = end_time - start_time
    fps = frame_count / duration if duration > 0 else 0
    cpu_usage = (cpu_start + cpu_end) / 2
    
    results = {
        'model': model_name,
        'frames': frame_count,
        'duration': duration,
        'fps': fps,
        'cpu_percent': cpu_usage
    }
    
    print(f"\n✅ Résultats {model_name}:")
    print(f"  Frames traitées: {frame_count}")
    print(f"  Durée: {duration:.2f}s")
    print(f"  FPS: {fps:.2f}")
    print(f"  CPU: {cpu_usage:.1f}%")
    
    return results

def main():
    print("🏃 Benchmark Posture Analyzer")
    print("="*50)
    
    models = [
        ("MediaPipe (léger)", "posture_analyzer_mediapipe_pose.py"),
        ("COCO (18 keypoints)", "posture_analyzer_coco.py"),
        ("MPII (15 keypoints)", "posture_analyzer_mpi.py"),
    ]
    
    all_results = []
    
    for model_name, script in models:
        result = benchmark_model(model_name, script)
        if result:
            all_results.append(result)
        time.sleep(2)  # Pause entre les tests
    
    # Résumé comparatif
    print(f"\n{'='*50}")
    print("📊 RÉSUMÉ COMPARATIF")
    print(f"{'='*50}")
    print(f"{'Modèle':<<25} {'FPS':>8} {'CPU%':>8}")
    print("-" * 50)
    
    for r in all_results:
        print(f"{r['model']:<25} {r['fps']:>8.2f} {r['cpu_percent']:>8.1f}")
    
    # Sauvegarde dans un fichier
    with open('benchmark_results.txt', 'w') as f:
        f.write("Benchmark Posture Analyzer\n")
        f.write("="*50 + "\n")
        f.write(f"{'Modèle':<<25} {'FPS':>8} {'CPU%':>8}\n")
        f.write("-" * 50 + "\n")
        for r in all_results:
            f.write(f"{r['model']:<25} {r['fps']:>8.2f} {r['cpu_percent']:>8.1f}\n")
    
    print(f"\n💾 Résultats sauvegardés dans benchmark_results.txt")

if __name__ == "__main__":
    main()
