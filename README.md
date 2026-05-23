# Posture Analyzer - Raspberry Pi

Analyse de posture humaine en temps réel sur Raspberry Pi.

## Fichiers

| Fichier | Description |
|---------|-------------|
| `posture_analyzer_coco.py` | Modèle COCO (18 keypoints) |
| `posture_analyzer_mediapipe_pose.py` | MediaPipe (léger) |
| `posture_analyzer_mpi.py` | Modèle MPII (15 keypoints) |
| `dashboard.py` | Dashboard Flask |
| `benchmark.py` | Script de benchmark |
| `benchmark_results.txt` | Résultats comparatifs |
| `start_posture.sh` | Script de lancement |

## Installation

```bash
conda activate posture_env
python3 dashboard.py
