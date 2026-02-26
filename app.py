import os

from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, send_file
from flask_cors import CORS
from camera_p2pnet import VideoCamera as VideoCameraP2PNet
from inferenceP2PNet import get_prediction as get_prediction_p2pnet
import mysql.connector
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import io
from datetime import datetime

from threading import Thread, Event
from collections import deque
import time

import gps_state

import torch


from werkzeug.utils import secure_filename

UPLOAD_FOLDER = './static/'
ALLOWED_EXTENSIONS = set(['.jpg', '.jpeg','mp4'])

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

CORS(app)

global event 
event = Event()


method = ''


_cameras = {}
_current_source = "webcam"

VIDEO_SOURCES = {
    "cam1": "static/cam1.mp4",
    "cam2": "static/cam2.mp4",
    "cam3": "static/cam3.mp4",
    "cam4": "static/cam4.mp4",
    "webcam": ""
}

_metrics_history = deque(maxlen=600) 
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'root',
    'database': 'crowd_management'
}

def _get_p2pnet_camera(source: str = "webcam"):
    global _cameras, _current_source
    _current_source = source

    if source not in VIDEO_SOURCES:
        source = "webcam"

    if source not in _cameras:
        print(f"[INFO] Starting camera: {source}")
        src = VIDEO_SOURCES[source]
        _cameras[source] = VideoCameraP2PNet(src)

    return _cameras[source]


def _record_metrics_from_camera(camera):
    try:
        m = getattr(camera, 'latest_metrics', None)
        if isinstance(m, dict) and m:
            _metrics_history.append(m)
    except Exception:
        pass

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        method = request.form.get('method')
        
        if request.form.get('upload-file') == 'upload-file':
            # Remove existing images
            files_in_dir = os.listdir(app.config['UPLOAD_FOLDER'])
            filtered_files = [file for file in files_in_dir if file.endswith(".jpg") or file.endswith(".jpeg") or file.endswith(".mp4")]
            for file in filtered_files:
                path = os.path.join(app.config['UPLOAD_FOLDER'], file)
                os.remove(path)

            # Upload new file
            if 'file' not in request.files:
                return redirect(request.url)
            file = request.files['file']
            if not file:
                return redirect(request.url)
            
            filename = secure_filename(file.filename)
            file_name1 = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_name1)
            print("GETTING PREDICTION")

            if file_name1.endswith(".mp4"):
                return render_template('result-video.html', File=file_name1, Method=method)
                
            if method == 'p2pnet':
                prediction, density = get_prediction_p2pnet(file_name1)
            else:
                return "Method not supported", 400
            
            if file_name1.endswith(".jpg") or file_name1.endswith(".jpeg"):
                return jsonify({
                    'prediction': prediction,
                    'file': filename,
                    'density': density,
                    'method': method
                })
                
        elif request.form.get('use-webcam') == 'use-webcam':
            return render_template('result-video.html', File='', Method=method)
          
    return render_template('dashboard.html')


@app.route('/dashboard', methods=['GET'])
def dashboard():
    return render_template('dashboard.html')

    
 
    


def gen(camera):
    while True:
        frame = camera.get_frame()
        _record_metrics_from_camera(camera)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

def gen_p2pnet(panel, source="webcam"):
    camera = _get_p2pnet_camera(source)
    while True:
        frame = camera.get_frame(panel=panel)
        _record_metrics_from_camera(camera)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')






@app.route("/video_feed", methods = ['GET', 'POST'])
def video_feed():
    method = request.args.get('method', 'p2pnet')
    panel = request.args.get('panel', 'grid')
    source = request.args.get('source', _current_source or 'webcam')
    if method == 'p2pnet':
        return Response(gen_p2pnet(panel, source), mimetype='multipart/x-mixed-replace; boundary=frame')

    else:
        return "Method not supported", 400


@app.route('/api/status', methods=['GET'])
def api_status():
    """Latest metrics for dashboard."""
    cam = _get_p2pnet_camera(_current_source or "webcam")
    m = getattr(cam, 'latest_metrics', None)
    if not isinstance(m, dict) or not m:
        return jsonify({
            'ok': False,
            'error': 'no_metrics_yet'
        })
    return jsonify({
        'ok': True,
        'metrics': m
    })


@app.route('/api/history', methods=['GET'])
def api_history():
    """Recent metrics time-series for charts."""
    limit = request.args.get('limit', default=300, type=int)
    limit = max(1, min(int(limit), 600))
    items = list(_metrics_history)[-limit:]
    return jsonify({
        'ok': True,
        'count': len(items),
        'items': items
    })


@app.route('/api/runtime', methods=['GET'])
def api_runtime():
    cam = _get_p2pnet_camera(_current_source or "webcam")
    prof = getattr(cam, 'prof', None)
    try:
        from camera_p2pnet import TORCH_COMPILE_ENABLED
    except Exception:
        TORCH_COMPILE_ENABLED = False

    gpu_name = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None

    return jsonify({
        'ok': True,
        'torch_version': getattr(torch, '__version__', None),
        'cuda_available': bool(torch.cuda.is_available()),
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'gpu_name': gpu_name,
        'torch_compile_enabled': bool(TORCH_COMPILE_ENABLED),
        'source': _current_source,
        'profiler': prof if isinstance(prof, dict) else {},
    })


@app.route('/api/gps', methods=['POST'])
def api_gps_post():
    data = request.get_json(silent=True) or {}
    lat = data.get('lat')
    lon = data.get('lon')
    accuracy = data.get('accuracy')
    ts = data.get('ts')

    if lat is None or lon is None:
        return jsonify({
            'ok': False,
            'error': 'missing_lat_lon',
        }), 400

    gps_state.set_latest(lat=lat, lon=lon, accuracy=accuracy, ts=ts)
    return jsonify({
        'ok': True,
    })


@app.route('/api/gps', methods=['GET'])
def api_gps_get():
    return jsonify({
        'ok': True,
        'gps': gps_state.get_latest(),
    })
  
@app.route('/api/live-metrics', methods=['GET'])
def get_live_metrics():
    try:
        connection = mysql.connector.connect(**db_config)
        cursor = connection.cursor(dictionary=True)
        query = """
            SELECT id, timestamp, count, density, velocity, risk_score, risk_level, fps
            FROM metrics
            ORDER BY id DESC
            LIMIT 20
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        return jsonify({'success': True, 'data': rows})
    except mysql.connector.Error as err:
        return jsonify({'success': False, 'error': str(err)})
    finally:
        if 'cursor' in locals():
            cursor.close()
        if 'connection' in locals() and connection.is_connected():
            connection.close()

@app.route('/download-full-report', methods=['GET'])
def download_full_report():
    try:
        connection = mysql.connector.connect(**db_config)
        cursor = connection.cursor(dictionary=True)

        # Fetch metrics data
        cursor.execute("SELECT * FROM metrics ORDER BY id DESC LIMIT 50")
        metrics_data = cursor.fetchall()

        # Fetch incidents data
        cursor.execute("SELECT * FROM incidents WHERE risk_level = 'CRITICAL'")
        incidents_data = cursor.fetchall()

        # Generate PDF
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()
        elements = []

        # Title
        title = Paragraph("Crowd Monitoring Officer Report", styles['Title'])
        elements.append(title)
        elements.append(Spacer(1, 12))

        # Generated Date & Time
        generated_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elements.append(Paragraph(f"Generated on: {generated_time}", styles['Normal']))
        elements.append(Spacer(1, 12))

        # Summary Section
        total_records = len(metrics_data)
        total_critical_alerts = len(incidents_data)
        highest_crowd_count = max([row['count'] for row in metrics_data], default=0)
        avg_density = sum([row['density'] for row in metrics_data]) / total_records if total_records > 0 else 0
        risk_summary = {"LOW": 0, "WARNING": 0, "CRITICAL": 0}
        for row in metrics_data:
            risk_summary[row['risk_level']] += 1

        summary = [
            f"Total Records: {total_records}",
            f"Total Critical Alerts: {total_critical_alerts}",
            f"Highest Crowd Count: {highest_crowd_count}",
            f"Average Density: {avg_density:.2f}",
            f"Risk Level Summary: LOW={risk_summary['LOW']}, WARNING={risk_summary['WARNING']}, CRITICAL={risk_summary['CRITICAL']}"
        ]
        for line in summary:
            elements.append(Paragraph(line, styles['Normal']))
        elements.append(Spacer(1, 12))

        # Metrics Table
        if metrics_data:
            table_data = [["Timestamp", "Count", "Density", "Risk Score", "Risk Level"]]
            for row in metrics_data:
                table_data.append([row['timestamp'], row['count'], row['density'], row['risk_score'], row['risk_level']])

            table = Table(table_data, hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ]))
            elements.append(table)
            elements.append(Spacer(1, 12))
        else:
            elements.append(Paragraph("No metrics data available.", styles['Normal']))

        # Incidents Section
        elements.append(Paragraph("Critical Incidents:", styles['Heading2']))
        if incidents_data:
            for incident in incidents_data:
                elements.append(Paragraph(f"Timestamp: {incident['timestamp']}", styles['Normal']))
                elements.append(Paragraph(f"Count: {incident['count']}", styles['Normal']))
                elements.append(Paragraph(f"Risk Score: {incident['risk_score']}", styles['Normal']))
                elements.append(Paragraph(f"Details: {incident['details']}", styles['Normal']))
                if incident['snapshot_path']:
                    try:
                        img = Image(incident['snapshot_path'])
                        img._restrictSize(400, 300)
                        elements.append(img)
                        elements.append(Paragraph("Snapshot", styles['Italic']))
                    except Exception as e:
                        elements.append(Paragraph("Error loading image.", styles['Normal']))
                elements.append(Spacer(1, 12))
        else:
            elements.append(Paragraph("No critical incidents available.", styles['Normal']))

        # Build PDF
        doc.build(elements)
        buffer.seek(0)

        return send_file(buffer, as_attachment=True, download_name=f"crowd_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", mimetype='application/pdf')

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        if 'cursor' in locals():
            cursor.close()
        if 'connection' in locals() and connection.is_connected():
            connection.close())

if __name__ == '__main__':
    #app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
    app.run(threaded=True,host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
