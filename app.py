import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, jsonify, redirect, url_for
import tensorflow as tf
import google.genai as genai  # Gemini API
import os

# ------------------- CONFIG GEMINI API -------------------
GEMINI_API_KEY = "YOUR_API_KEY_HERE"  # <-- Add your API key here
client = genai.Client(api_key=GEMINI_API_KEY)

# ------------------- LOAD EMOTION MODEL -------------------
emotion_model = tf.keras.models.load_model("emotion_model.h5")
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ------------------- MEDIA PIPE FACE DETECTION -------------------
mp_face_detection = mp.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# ------------------- FLASK APP -------------------
app = Flask(__name__)

# Session data
session_history = []

# ------------------- VIDEO CAPTURE -------------------
cap = cv2.VideoCapture(0)

def detect_emotion(frame):
    """Detect face and predict emotion"""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = x1 + int(bbox.width * w)
            y2 = y1 + int(bbox.height * h)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                return 'no face', 0.0, frame

            # Preprocess face for model
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.expand_dims(face, axis=(0, -1))
            preds = emotion_model.predict(face)
            label = emotion_labels[np.argmax(preds)]
            score = float(np.max(preds))

            # Draw bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {score*100:.1f}%", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            
            return label, score, frame
    else:
        return 'no face', 0.0, frame

def generate_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # Flip horizontally
        label, score, frame = detect_emotion(frame)
        # Save to session history
        session_history.append({'label': label, 'score': score})
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ------------------- FLASK ROUTES -------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/emotion_data')
def emotion_data():
    if session_history:
        last = session_history[-1]
        return jsonify({'label': last['label'], 'score': last['score']})
    return jsonify({'label': 'no face', 'score': 0.0})

@app.route('/end_session')
def end_session():
    # Generate feedback using Gemini API
    try:
        history_text = "\n".join([f"{s['label']} ({s['score']*100:.1f}%)" for s in session_history[-20:]])
        prompt = f"Give feedback for a student based on the following emotion history:\n{history_text}"
        response = client.generate_text(model="gemini-1.5", prompt=prompt)
        feedback = response.output_text
    except Exception as e:
        feedback = f"Could not generate feedback: {e}"
    
    # Clear session
    session_history.clear()
    return render_template('feedback.html', feedback=feedback)

# ------------------- RUN -------------------
if __name__ == '__main__':
    app.run(debug=True)
