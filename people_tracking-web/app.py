from flask import Flask, render_template, Response, jsonify
import cv2
import time
from collections import defaultdict, deque


from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

from utils.utils_directions import compute_direction, pixel_speed, classify_action

app = Flask(__name__)

# -------------------------
# Model & Tracker
# -------------------------
# Put yolov8n.pt in project root (or let Ultralytics auto-download)
MODEL_PATH = "yolov8n.pt"
model = YOLO(MODEL_PATH)

tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_cosine_distance=0.2,
    nms_max_overlap=1.0,
    embedder="mobilenet",
    half=True
)

# -------------------------
# Video / State
# -------------------------
cap = None
running = False

# Per-track recent centroids for direction; and last center for speed
trajectories = defaultdict(lambda: deque(maxlen=20))
prev_centers = {}

# Live stats exposed to webpage
last_people_count = 0
fps_start_time = time.time()
frame_count = 0
last_fps = 0.0

def _open_camera():
    global cap
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        # Optional: set your preferred resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

def _release_camera():
    global cap
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
        cap = None

def gen_frames():
    global running, cap, frame_count, last_fps, last_people_count
    global fps_start_time, prev_centers, trajectories

    _open_camera()
    running = True

    while running:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1

        # -------------------------
        # Detection (YOLOv8)
        # -------------------------
        # stream=True returns a generator; we loop but expect a single result per image
        results = model(frame, stream=True, verbose=False)

        detections = []  # DeepSORT format: [ [x,y,w,h], conf, class_name_or_id ]
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id != 0:  # 0 == 'person' in COCO
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0])
                detections.append(([x1, y1, (x2 - x1), (y2 - y1)], conf, cls_id))

        # -------------------------
        # Tracking (DeepSORT)
        # -------------------------
        tracks = tracker.update_tracks(detections, frame=frame)

        person_count = 0
        # Draw each confirmed track
        for t in tracks:
            if not t.is_confirmed():
                continue
            person_count += 1
            track_id = t.track_id
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Update trajectory for direction estimation
            trajectories[track_id].append((cx, cy))
            direction, (dx, dy) = compute_direction(trajectories[track_id])

            # Speed & action classification
            action = "Stationary"
            if track_id in prev_centers:
                spd = pixel_speed(prev_centers[track_id], (cx, cy))
                action = classify_action(spd, walk_thresh=2.0, run_thresh=15.0)
            prev_centers[track_id] = (cx, cy)

            # Pick color by action
            color = (255, 255, 255)  # default
            if action == "Walking":
                color = (0, 255, 255)  # yellow-ish
            elif action == "Running":
                color = (0, 0, 255)    # red
            else:
                color = (0, 255, 0)    # green for stationary / detected

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw recent motion arrow if available
            if len(trajectories[track_id]) >= 2:
                p0 = trajectories[track_id][-2]
                p1 = trajectories[track_id][-1]
                cv2.arrowedLine(frame, p0, p1, (255, 255, 255), 2, tipLength=0.3)

            # Label
            label = f"ID {track_id} | {action} | {direction}"
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # -------------------------
        # FPS + Count overlay
        # -------------------------
        elapsed = time.time() - fps_start_time
        if elapsed > 0:
            last_fps = frame_count / elapsed
        last_people_count = person_count
        cv2.putText(frame, f"FPS: {last_fps:.1f} | People: {person_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 200, 255), 2)

        # -------------------------
        # MJPEG encode & yield
        # -------------------------
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        jpg = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")

    # Clean up when loop stops
    _release_camera()
    prev_centers.clear()
    trajectories.clear()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stop", methods=["GET"])
def stop():
    global running
    running = False
    return "Camera stopped!"

@app.route("/start", methods=["GET"])
def start():
    global running
    if not running:
        running = True
    return "Camera started!"

@app.route("/stats", methods=["GET"])
def stats():
    return jsonify({
        "people": int(last_people_count),
        "fps": float(f"{last_fps:.2f}")
    })

if __name__ == "__main__":
    # IMPORTANT on Windows: avoid Flask reloader opening the camera twice
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
