#!/usr/bin/env python3
"""
Flask Web Application for Neural Style Transfer
Interactive web interface with real-time preview and batch processing
"""

from flask import Flask, render_template, request, jsonify, send_file, url_for
import torch
import os
import uuid
import base64
from io import BytesIO
from PIL import Image
import numpy as np
from werkzeug.utils import secure_filename
import json
import threading
import time
from queue import Queue
from style_transfer import NeuralStyleTransfer
from multi_style import MultiStyleTransfer

app = Flask(__name__)
app.config['SECRET_KEY'] = 'neural-style-transfer-secret-key'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('static/templates', exist_ok=True)

# Global processing queue
processing_queue = Queue()
processing_results = {}
processing_lock = threading.Lock()

# Initialize style transfer models
device = 'cuda' if torch.cuda.is_available() else 'cpu'
style_transfer = NeuralStyleTransfer(device=device)
multi_style_transfer = MultiStyleTransfer(device=device)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_style_transfer_worker():
    """Background worker for processing style transfer jobs"""
    while True:
        try:
            job = processing_queue.get(timeout=1)
            job_id = job['id']
            
            with processing_lock:
                processing_results[job_id]['status'] = 'processing'
                processing_results[job_id]['progress'] = 0
            
            try:
                if job['type'] == 'single':
                    # Single style transfer
                    result_img = style_transfer.transfer_style(
                        content_path=job['content_path'],
                        style_path=job['style_path'],
                        output_path=job['output_path'],
                        num_iterations=job.get('iterations', 500),
                        lr=job.get('lr', 0.01)
                    )
                elif job['type'] == 'multi':
                    # Multi-style transfer
                    result_img = multi_style_transfer.transfer_multi_style(
                        content_path=job['content_path'],
                        style_paths=job['style_paths'],
                        style_weights=job['style_weights'],
                        output_path=job['output_path'],
                        num_iterations=job.get('iterations', 500),
                        lr=job.get('lr', 0.01)
                    )
                
                with processing_lock:
                    processing_results[job_id]['status'] = 'completed'
                    processing_results[job_id]['progress'] = 100
                    processing_results[job_id]['output_url'] = url_for('download_result', filename=os.path.basename(job['output_path']))
                
            except Exception as e:
                with processing_lock:
                    processing_results[job_id]['status'] = 'error'
                    processing_results[job_id]['error'] = str(e)
            
        except:
            time.sleep(0.1)
            continue

# Start background worker
worker_thread = threading.Thread(target=process_style_transfer_worker, daemon=True)
worker_thread.start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle file uploads"""
    if 'content' not in request.files:
        return jsonify({'error': 'No content file provided'}), 400
    
    content_file = request.files['content']
    if content_file.filename == '' or not allowed_file(content_file.filename):
        return jsonify({'error': 'Invalid content file'}), 400
    
    # Save content file
    content_filename = secure_filename(f"{uuid.uuid4()}_{content_file.filename}")
    content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
    content_file.save(content_path)
    
    # Handle style files
    style_paths = []
    style_files = request.files.getlist('styles')
    
    for style_file in style_files:
        if style_file.filename != '' and allowed_file(style_file.filename):
            style_filename = secure_filename(f"{uuid.uuid4()}_{style_file.filename}")
            style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
            style_file.save(style_path)
            style_paths.append(style_path)
    
    if not style_paths:
        return jsonify({'error': 'No valid style files provided'}), 400
    
    return jsonify({
        'content_path': content_path,
        'style_paths': style_paths,
        'content_url': url_for('uploaded_file', filename=content_filename),
        'style_urls': [url_for('uploaded_file', filename=os.path.basename(path)) for path in style_paths]
    })

@app.route('/process', methods=['POST'])
def process_style_transfer():
    """Start style transfer processing"""
    data = request.get_json()
    
    job_id = str(uuid.uuid4())
    output_filename = f"result_{job_id}.jpg"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    # Create processing job
    job = {
        'id': job_id,
        'content_path': data['content_path'],
        'output_path': output_path,
        'iterations': data.get('iterations', 500),
        'lr': data.get('lr', 0.01)
    }
    
    if len(data['style_paths']) == 1:
        # Single style transfer
        job['type'] = 'single'
        job['style_path'] = data['style_paths'][0]
    else:
        # Multi-style transfer
        job['type'] = 'multi'
        job['style_paths'] = data['style_paths']
        job['style_weights'] = data.get('style_weights', [1.0] * len(data['style_paths']))
    
    # Add to processing queue
    with processing_lock:
        processing_results[job_id] = {
            'status': 'queued',
            'progress': 0
        }
    
    processing_queue.put(job)
    
    return jsonify({'job_id': job_id})

@app.route('/status/<job_id>')
def get_processing_status(job_id):
    """Get processing status for a job"""
    with processing_lock:
        if job_id not in processing_results:
            return jsonify({'error': 'Job not found'}), 404
        
        return jsonify(processing_results[job_id])

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

@app.route('/download/<filename>')
def download_result(filename):
    """Download result files"""
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename), as_attachment=True)

@app.route('/gallery')
def gallery():
    """Show gallery of results"""
    output_files = []
    for filename in os.listdir(app.config['OUTPUT_FOLDER']):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            output_files.append({
                'filename': filename,
                'url': url_for('download_result', filename=filename)
            })
    
    return render_template('gallery.html', files=output_files)

@app.route('/api/presets')
def get_presets():
    """Get style transfer presets"""
    presets = [
        {'name': 'Fast', 'iterations': 300, 'lr': 0.02},
        {'name': 'Balanced', 'iterations': 500, 'lr': 0.01},
        {'name': 'High Quality', 'iterations': 1000, 'lr': 0.005},
        {'name': 'Ultra Quality', 'iterations': 2000, 'lr': 0.002}
    ]
    return jsonify(presets)

# Create HTML templates
index_template = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neural Style Transfer</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { text-align: center; margin-bottom: 30px; }
        .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; border-radius: 5px; }
        .upload-area.dragover { border-color: #007bff; background: #f8f9fa; }
        .preview-area { display: flex; gap: 20px; margin: 20px 0; flex-wrap: wrap; }
        .preview-box { flex: 1; min-width: 200px; }
        .preview-box img { max-width: 100%; height: 200px; object-fit: cover; border-radius: 5px; }
        .controls { margin: 20px 0; }
        .control-group { margin: 15px 0; }
        .btn { background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
        .btn:hover { background: #0056b3; }
        .btn:disabled { background: #ccc; cursor: not-allowed; }
        .progress-bar { width: 100%; height: 20px; background: #f0f0f0; border-radius: 10px; overflow: hidden; margin: 10px 0; }
        .progress-fill { height: 100%; background: #007bff; transition: width 0.3s; }
        .result-area { margin-top: 30px; text-align: center; }
        .status { padding: 10px; margin: 10px 0; border-radius: 5px; }
        .status.processing { background: #fff3cd; color: #856404; }
        .status.completed { background: #d4edda; color: #155724; }
        .status.error { background: #f8d7da; color: #721c24; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎨 Neural Style Transfer</h1>
            <p>Transform your images with artistic style using deep learning</p>
        </div>

        <div class="upload-section">
            <h3>1. Upload Content Image</h3>
            <div class="upload-area" id="contentUpload">
                <p>Drag and drop your content image here or click to browse</p>
                <input type="file" id="contentFile" accept="image/*" style="display: none;">
            </div>

            <h3>2. Upload Style Images</h3>
            <div class="upload-area" id="styleUpload">
                <p>Drag and drop style images here or click to browse (multiple files supported)</p>
                <input type="file" id="styleFiles" accept="image/*" multiple style="display: none;">
            </div>
        </div>

        <div class="preview-area" id="previewArea" style="display: none;">
            <div class="preview-box">
                <h4>Content</h4>
                <img id="contentPreview" alt="Content preview">
            </div>
            <div class="preview-box">
                <h4>Style(s)</h4>
                <div id="stylePreview"></div>
            </div>
        </div>

        <div class="controls" id="controls" style="display: none;">
            <h3>3. Settings</h3>
            <div class="control-group">
                <label>Quality Preset:</label>
                <select id="qualityPreset">
                    <option value="fast">Fast (300 iterations)</option>
                    <option value="balanced" selected>Balanced (500 iterations)</option>
                    <option value="high">High Quality (1000 iterations)</option>
                    <option value="ultra">Ultra Quality (2000 iterations)</option>
                </select>
            </div>
            <div class="control-group" id="weightsControl" style="display: none;">
                <label>Style Weights:</label>
                <div id="weightSliders"></div>
            </div>
            <button class="btn" id="processBtn" onclick="startProcessing()">🚀 Start Style Transfer</button>
        </div>

        <div class="result-area" id="resultArea" style="display: none;">
            <div id="status" class="status"></div>
            <div class="progress-bar">
                <div class="progress-fill" id="progressFill" style="width: 0%;"></div>
            </div>
            <div id="result"></div>
        </div>
    </div>

    <script>
        let contentPath = null;
        let stylePaths = [];
        let currentJobId = null;

        // File upload handling
        document.getElementById('contentUpload').addEventListener('click', () => {
            document.getElementById('contentFile').click();
        });

        document.getElementById('styleUpload').addEventListener('click', () => {
            document.getElementById('styleFiles').click();
        });

        document.getElementById('contentFile').addEventListener('change', handleContentUpload);
        document.getElementById('styleFiles').addEventListener('change', handleStyleUpload);

        // Drag and drop
        ['contentUpload', 'styleUpload'].forEach(id => {
            const element = document.getElementById(id);
            element.addEventListener('dragover', (e) => {
                e.preventDefault();
                element.classList.add('dragover');
            });
            element.addEventListener('dragleave', () => {
                element.classList.remove('dragover');
            });
            element.addEventListener('drop', (e) => {
                e.preventDefault();
                element.classList.remove('dragover');
                if (id === 'contentUpload') {
                    handleContentUpload({target: {files: e.dataTransfer.files}});
                } else {
                    handleStyleUpload({target: {files: e.dataTransfer.files}});
                }
            });
        });

        function handleContentUpload(event) {
            const file = event.target.files[0];
            if (file) {
                uploadFiles([file], 'content');
            }
        }

        function handleStyleUpload(event) {
            const files = Array.from(event.target.files);
            if (files.length > 0) {
                uploadFiles(files, 'style');
            }
        }

        function uploadFiles(files, type) {
            const formData = new FormData();
            
            if (type === 'content') {
                formData.append('content', files[0]);
                // Add dummy style for upload endpoint
                formData.append('styles', new File([''], 'dummy.jpg'));
            } else {
                // Add dummy content for upload endpoint
                formData.append('content', new File([''], 'dummy.jpg'));
                files.forEach(file => formData.append('styles', file));
            }

            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    alert('Upload error: ' + data.error);
                } else {
                    if (type === 'content') {
                        contentPath = data.content_path;
                        document.getElementById('contentPreview').src = data.content_url;
                    } else {
                        stylePaths = data.style_paths;
                        const stylePreview = document.getElementById('stylePreview');
                        stylePreview.innerHTML = '';
                        data.style_urls.forEach(url => {
                            const img = document.createElement('img');
                            img.src = url;
                            img.style.width = '100px';
                            img.style.height = '100px';
                            img.style.objectFit = 'cover';
                            img.style.margin = '5px';
                            img.style.borderRadius = '5px';
                            stylePreview.appendChild(img);
                        });
                        
                        // Show weight controls for multiple styles
                        if (stylePaths.length > 1) {
                            showWeightControls();
                        }
                    }
                    
                    if (contentPath && stylePaths.length > 0) {
                        document.getElementById('previewArea').style.display = 'flex';
                        document.getElementById('controls').style.display = 'block';
                    }
                }
            })
            .catch(error => {
                alert('Upload failed: ' + error);
            });
        }

        function showWeightControls() {
            document.getElementById('weightsControl').style.display = 'block';
            const container = document.getElementById('weightSliders');
            container.innerHTML = '';
            
            stylePaths.forEach((path, index) => {
                const div = document.createElement('div');
                div.innerHTML = `
                    <label>Style ${index + 1}: <span id="weight${index}">1.0</span></label>
                    <input type="range" min="0" max="2" step="0.1" value="1.0" 
                           onchange="document.getElementById('weight${index}').textContent = this.value">
                `;
                container.appendChild(div);
            });
        }

        function startProcessing() {
            const preset = document.getElementById('qualityPreset').value;
            const presets = {
                fast: {iterations: 300, lr: 0.02},
                balanced: {iterations: 500, lr: 0.01},
                high: {iterations: 1000, lr: 0.005},
                ultra: {iterations: 2000, lr: 0.002}
            };

            let styleWeights = [];
            if (stylePaths.length > 1) {
                for (let i = 0; i < stylePaths.length; i++) {
                    const slider = document.querySelector(`#weightSliders input:nth-child(${i + 1})`);
                    styleWeights.push(parseFloat(slider ? slider.value : 1.0));
                }
            }

            const requestData = {
                content_path: contentPath,
                style_paths: stylePaths,
                style_weights: styleWeights,
                ...presets[preset]
            };

            fetch('/process', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(requestData)
            })
            .then(response => response.json())
            .then(data => {
                currentJobId = data.job_id;
                document.getElementById('resultArea').style.display = 'block';
                document.getElementById('processBtn').disabled = true;
                pollStatus();
            })
            .catch(error => {
                alert('Processing failed: ' + error);
            });
        }

        function pollStatus() {
            if (!currentJobId) return;

            fetch(`/status/${currentJobId}`)
            .then(response => response.json())
            .then(data => {
                const statusElement = document.getElementById('status');
                const progressElement = document.getElementById('progressFill');
                
                statusElement.className = `status ${data.status}`;
                
                if (data.status === 'queued') {
                    statusElement.textContent = 'Queued for processing...';
                    setTimeout(pollStatus, 1000);
                } else if (data.status === 'processing') {
                    statusElement.textContent = `Processing... ${data.progress}%`;
                    progressElement.style.width = `${data.progress}%`;
                    setTimeout(pollStatus, 2000);
                } else if (data.status === 'completed') {
                    statusElement.textContent = 'Style transfer completed!';
                    progressElement.style.width = '100%';
                    
                    const resultDiv = document.getElementById('result');
                    resultDiv.innerHTML = `
                        <img src="${data.output_url}" style="max-width: 100%; margin: 20px 0; border-radius: 5px;">
                        <br>
                        <a href="${data.output_url}" class="btn" download>📥 Download Result</a>
                    `;
                    
                    document.getElementById('processBtn').disabled = false;
                } else if (data.status === 'error') {
                    statusElement.textContent = `Error: ${data.error}`;
                    document.getElementById('processBtn').disabled = false;
                }
            })
            .catch(error => {
                console.error('Status polling failed:', error);
                setTimeout(pollStatus, 5000);
            });
        }
    </script>
</body>
</html>
'''

gallery_template = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Style Transfer Gallery</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; }
        .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }
        .gallery-item { background: white; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .gallery-item img { width: 100%; height: 200px; object-fit: cover; }
        .gallery-item .info { padding: 15px; text-align: center; }
        .btn { background: #007bff; color: white; padding: 8px 16px; text-decoration: none; border-radius: 5px; display: inline-block; }
        .btn:hover { background: #0056b3; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🖼️ Style Transfer Gallery</h1>
            <a href="/" class="btn">← Back to Style Transfer</a>
        </div>
        
        <div class="gallery">
            {% for file in files %}
            <div class="gallery-item">
                <img src="{{ file.url }}" alt="{{ file.filename }}">
                <div class="info">
                    <p>{{ file.filename }}</p>
                    <a href="{{ file.url }}" class="btn" download>Download</a>
                </div>
            </div>
            {% endfor %}
        </div>
    </div>
</body>
</html>
'''

# Write templates to files
with open('static/templates/index.html', 'w') as f:
    f.write(index_template)

with open('static/templates/gallery.html', 'w') as f:
    f.write(gallery_template)

if __name__ == '__main__':
    print("🚀 Starting Neural Style Transfer Web Application")
    print(f"📱 Device: {device}")
    print("🌐 Open http://localhost:5000 in your browser")
    
    app.run(debug=True, host='0.0.0.0', port=5000)