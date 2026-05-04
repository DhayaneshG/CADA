from flask import Flask, render_template, jsonify
import cv2
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO("yolov8n.pt")

cap1 = cv2.VideoCapture("static/cam1.mp4")
cap2 = cv2.VideoCapture("static/cam2.mp4")
cap3 = cv2.VideoCapture("static/cam3.mp4")
cap4 = cv2.VideoCapture("static/cam4.mp4")

counts = {"A":0,"B":0,"C":0,"D":0}

def process_counts():
    global counts

    def detect(cap):
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES,0)
            ret, frame = cap.read()

        results = model(frame, verbose=False)
        c = 0
        for box in results[0].boxes:
            if int(box.cls[0]) == 0:
                c += 1
        return c

    counts["A"] = detect(cap1)
    counts["B"] = detect(cap2)
    counts["C"] = detect(cap3)
    counts["D"] = detect(cap4)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/data')
def data():
    process_counts()
    crowded = max(counts, key=counts.get)
    return jsonify({
        "A":counts["A"],
        "B":counts["B"],
        "C":counts["C"],
        "D":counts["D"],
        "crowded":crowded
    })

if __name__ == "__main__":
    app.run(debug=True)