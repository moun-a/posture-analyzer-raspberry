from flask import Flask, render_template_string, jsonify
import sqlite3
import os

app = Flask(__name__)
DB_PATH = 'posture_logs.db'

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Posture Analyzer - Dashboard</title>
    <style>
        body { font-family: Arial; margin: 40px; background: #1a1a2e; color: white; }
        h1 { color: #e94560; }
        .card { background: #16213e; padding: 20px; margin: 10px 0; border-radius: 10px; }
        .metric { font-size: 24px; }
        .status-ok { color: #4ecca3; }
        .status-bad { color: #e94560; }
        table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid #e94560; }
        th { background: #0f3460; }
    </style>
    <meta http-equiv="refresh" content="5">
</head>
<body>
    <h1>Posture Analyzer Dashboard</h1>
    <div class="card">
        <h2>Statistiques en temps reel</h2>
        <p>Total analyses: <span class="metric">{{ stats.total }}</span></p>
        <p>Postures correctes: <span class="metric status-ok">{{ stats.good }}</span></p>
        <p>Postures incorrectes: <span class="metric status-bad">{{ stats.bad }}</span></p>
    </div>
    <div class="card">
        <h2>Dernieres analyses</h2>
        <table>
            <tr><th>Date</th><th>Mouvement</th><th>Articulation</th><th>Angle</th><th>Cible</th><th>Status</th></tr>
            {% for row in logs %}
            <tr>
                <td>{{ row.timestamp }}</td>
                <td>{{ row.movement }}</td>
                <td>{{ row.joint_name }}</td>
                <td>{{ "%.1f"|format(row.measured_angle) }} deg</td>
                <td>{{ "%.1f"|format(row.target_angle) }} deg</td>
                <td class="status-{{ 'ok' if row.status == 'OK' else 'bad' }}">{{ row.status }}</td>
            </tr>
            {% endfor %}
        </table>
    </div>
</body>
</html>
"""


def get_stats():
    if not os.path.exists(DB_PATH):
        return {'total': 0, 'good': 0, 'bad': 0}
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute("SELECT COUNT(*), SUM(CASE WHEN status='OK' THEN 1 ELSE 0 END), SUM(CASE WHEN status!='OK' THEN 1 ELSE 0 END) FROM pose_logs")
        result = c.fetchone()
        total = result[0] or 0
        good = result[1] or 0
        bad = result[2] or 0
        return {'total': total, 'good': good, 'bad': bad}
    except Exception as e:
        print(f"Erreur stats: {e}")
        return {'total': 0, 'good': 0, 'bad': 0}
    finally:
        conn.close()


def get_logs(limit=50):
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    try:
        c.execute("SELECT * FROM pose_logs ORDER BY timestamp DESC LIMIT ?", (limit,))
        return [dict(row) for row in c.fetchall()]
    except Exception as e:
        print(f"Erreur logs: {e}")
        return []
    finally:
        conn.close()


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, stats=get_stats(), logs=get_logs())


@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())


@app.route('/api/logs')
def api_logs():
    return jsonify(get_logs())


if __name__ == '__main__':
    print("Dashboard lance sur http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
