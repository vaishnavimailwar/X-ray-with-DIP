from flask import Flask, request, jsonify, send_file, render_template, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import base64
import io
import os
import json
import time
from PIL import Image

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
HISTORY_FILE = 'history.json'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f)

def encode_image(img_array):
    """Encode numpy image to base64 string"""
    _, buffer = cv2.imencode('.png', img_array)
    img_bytes = buffer.tobytes()
    return base64.b64encode(img_bytes).decode('utf-8')

def process_xray(image_bytes):
    """Full image processing pipeline"""
    # Step 1: Load image
    nparr = np.frombuffer(image_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if original is None:
        raise ValueError("Could not decode image")
    
    # Resize if too large for consistent processing
    max_dim = 800
    h, w = original.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        original = cv2.resize(original, (int(w*scale), int(h*scale)))

    # Step 2: Grayscale conversion
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    
    # Step 3: CLAHE contrast enhancement (important for X-rays)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Step 4: Gaussian blur (noise reduction)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
    
    # Step 5: Canny edge detection
    # Compute automatic thresholds using Otsu's method
    otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_thresh = int(otsu_thresh * 0.4)
    high_thresh = int(otsu_thresh * 1.1)
    edges = cv2.Canny(blurred, low_thresh, high_thresh)
    
    # Step 6: Morphological operations
    # Dilation to close small gaps in edges
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.dilate(edges, kernel_dilate, iterations=1)
    
    # Morphological closing to connect nearby edges
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel_close)
    
    # Step 7: Feature extraction
    features = extract_features(edges, closed, enhanced, original)
    
    # Step 8: Detection + confidence
    result = classify_fracture(features)
    
    # Step 9: Generate visualizations
    images = generate_visualizations(original, gray, enhanced, blurred, edges, closed, result)
    
    return result, images, features

def extract_features(edges, morph, enhanced, original):
    """Extract diagnostic features from processed images"""
    h, w = edges.shape
    total_pixels = h * w

    # 1. Edge density: ratio of edge pixels
    edge_density = np.sum(edges > 0) / total_pixels

    # 2. Find contours in morphological result
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 3. Analyze contour properties for fracture-like shapes
    fracture_contours = []
    long_thin_count = 0
    irregular_count = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 10:
            continue
        
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        
        # Compactness (circularity): 4*pi*area/perimeter^2
        compactness = (4 * np.pi * area) / (perimeter ** 2)
        
        # Get bounding box aspect ratio
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
        
        # Fracture characteristics: low compactness (elongated/irregular), high aspect ratio
        if compactness < 0.15 and aspect > 3.0 and area > 50:
            long_thin_count += 1
            fracture_contours.append(cnt)
        
        # Highly irregular (very low compactness)
        if compactness < 0.05 and area > 30:
            irregular_count += 1
    
    # 4. Gradient analysis for local intensity discontinuities
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    high_gradient_ratio = np.sum(gradient_mag > np.percentile(gradient_mag, 92)) / total_pixels
    gradient_std = np.std(gradient_mag)
    gradient_mean = np.mean(gradient_mag)
    gradient_cv = gradient_std / (gradient_mean + 1e-5)  # Coefficient of variation
    
    # 5. Line detection (Hough transform) for crack-like straight lines
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                             minLineLength=max(20, min(h, w)//15),
                             maxLineGap=10)
    
    line_count = len(lines) if lines is not None else 0
    
    # Analyze line orientations — fractures tend to be at oblique angles
    oblique_lines = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
            if 15 < angle < 75 or 105 < angle < 165:
                oblique_lines += 1

    # 6. Bone region intensity analysis
    _, bone_mask = cv2.threshold(enhanced, 100, 255, cv2.THRESH_BINARY)
    bone_region = enhanced[bone_mask > 0]
    bone_intensity_std = np.std(bone_region) if len(bone_region) > 0 else 0
    
    return {
        'edge_density': float(edge_density),
        'long_thin_count': int(long_thin_count),
        'irregular_count': int(irregular_count),
        'total_contours': len(contours),
        'high_gradient_ratio': float(high_gradient_ratio),
        'gradient_cv': float(gradient_cv),
        'line_count': int(line_count),
        'oblique_lines': int(oblique_lines),
        'bone_intensity_std': float(bone_intensity_std),
        'fracture_contours': fracture_contours,
        'all_contours': contours
    }

def classify_fracture(features):
    """Rule-based fracture classification with confidence scoring"""
    score = 0.0
    max_score = 100.0
    reasons = []

    # Rule 1: Long thin contours (crack-like structures) — strong indicator
    if features['long_thin_count'] >= 3:
        score += 30
        reasons.append(f"Detected {features['long_thin_count']} elongated irregular structures")
    elif features['long_thin_count'] >= 1:
        score += 15
        reasons.append(f"Detected {features['long_thin_count']} elongated structure(s)")

    # Rule 2: High gradient coefficient of variation — local intensity discontinuity
    if features['gradient_cv'] > 2.5:
        score += 25
        reasons.append("High intensity discontinuity detected")
    elif features['gradient_cv'] > 1.8:
        score += 12
        reasons.append("Moderate intensity discontinuity")

    # Rule 3: Oblique lines (fracture lines tend to be oblique)
    if features['oblique_lines'] >= 5:
        score += 20
        reasons.append(f"{features['oblique_lines']} oblique line(s) detected")
    elif features['oblique_lines'] >= 2:
        score += 10
        reasons.append(f"{features['oblique_lines']} oblique line(s) detected")

    # Rule 4: High gradient density
    if features['high_gradient_ratio'] > 0.08:
        score += 15
        reasons.append("Elevated edge irregularity density")
    elif features['high_gradient_ratio'] > 0.05:
        score += 7
        reasons.append("Moderate edge irregularity")

    # Rule 5: Bone intensity variation
    if features['bone_intensity_std'] > 60:
        score += 10
        reasons.append("High bone tissue variation")
    elif features['bone_intensity_std'] > 45:
        score += 5
        reasons.append("Moderate bone tissue variation")

    confidence = min(score / max_score * 100, 97)

    # Detection threshold: 35% confidence
    detected = confidence >= 35

    if not detected:
        reasons = ["Normal bone structure pattern", "Edge continuity within expected range",
                   "No significant fracture indicators found"]

    return {
        'detected': detected,
        'confidence': round(confidence, 1),
        'label': 'Fracture Detected' if detected else 'No Fracture Detected',
        'severity': get_severity(confidence) if detected else 'N/A',
        'reasons': reasons[:4]
    }

def get_severity(confidence):
    if confidence >= 70:
        return 'High Risk'
    elif confidence >= 50:
        return 'Moderate Risk'
    else:
        return 'Low Risk'

def generate_visualizations(original, gray, enhanced, blurred, edges, closed, result):
    """Generate all processed images for display"""
    imgs = {}
    
    # Original
    imgs['original'] = encode_image(original)
    
    # Grayscale
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    imgs['grayscale'] = encode_image(gray_bgr)
    
    # Enhanced (CLAHE)
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    imgs['enhanced'] = encode_image(enhanced_bgr)
    
    # Blurred
    blurred_bgr = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
    imgs['blurred'] = encode_image(blurred_bgr)
    
    # Edge detection
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    imgs['edges'] = encode_image(edges_bgr)
    
    # Morphological
    closed_bgr = cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)
    imgs['morphological'] = encode_image(closed_bgr)
    
    # Detection overlay
    overlay = original.copy()
    
    if result['detected']:
        # Color: red for detected regions
        color_mask = np.zeros_like(original)
        color_mask[closed > 0] = [0, 0, 200]  # Red channel
        overlay = cv2.addWeighted(overlay, 0.75, color_mask, 0.45, 0)
        
        # Draw fracture contours
        if 'fracture_contours' in result:
            pass  # contours already applied
    else:
        # Green tint for no fracture
        color_mask = np.zeros_like(original)
        color_mask[closed > 0] = [0, 180, 0]
        overlay = cv2.addWeighted(overlay, 0.8, color_mask, 0.3, 0)
    
    # Add label text
    label = result['label']
    conf = f"Confidence: {result['confidence']}%"
    color = (0, 0, 220) if result['detected'] else (0, 160, 0)
    
    cv2.putText(overlay, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(overlay, conf, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    
    imgs['detection'] = encode_image(overlay)
    
    return imgs


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        image_bytes = file.read()
        result, images, features = process_xray(image_bytes)
        
        # Save to history
        history = load_history()
        history_entry = {
            'id': int(time.time() * 1000),
            'filename': file.filename,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'detected': result['detected'],
            'confidence': result['confidence'],
            'severity': result['severity'],
            'label': result['label']
        }
        history.insert(0, history_entry)
        history = history[:20]  # Keep last 20
        save_history(history)
        
        return jsonify({
            'result': result,
            'images': images,
            'features': {
                'edge_density': round(features['edge_density'] * 100, 2),
                'long_thin_count': features['long_thin_count'],
                'line_count': features['line_count'],
                'oblique_lines': features['oblique_lines'],
                'gradient_cv': round(features['gradient_cv'], 3),
                'bone_intensity_std': round(features['bone_intensity_std'], 2)
            },
            'history_entry': history_entry
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify(load_history())

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'X-Ray Analysis API running'})

if __name__ == '__main__':
    print("Starting OsteoScan API from app1.py ...")
    app.run(debug=False, host='0.0.0.0', port=5050)