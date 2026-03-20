"""
Face and emotion detection using OpenCV plus the FER+ ONNX model.
"""

import os
import sys
import urllib.request
from collections import deque

if sys.version_info >= (3, 13):
    print(
        "This app is not stable in the current Python environment.\n"
        "Please run it from a Python 3.12 environment, for example:\n"
        "  conda env create -f environment.yml\n"
        "  conda activate mood-mirror\n"
        "  python face_detection.py"
    )
    raise SystemExit(1)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import mediapipe as mp
except ImportError:
    mp = None

MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "emotion-ferplus-8.onnx")

EMOTION_LABELS = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
]

EMOTION_MAP = {
    "neutral": ("Neutral", "😐"),
    "happiness": ("Happy", "😊"),
    "happy": ("Happy", "😊"),
    "sadness": ("Sad", "😢"),
    "sad": ("Sad", "😢"),
    "anger": ("Angry", "😠"),
    "angry": ("Angry", "😠"),
    "surprise": ("Surprised", "😲"),
    "fear": ("Scared", "😨"),
    "disgust": ("Disgusted", "🤢"),
    "contempt": ("Contempt", "😒"),
}

EMOTION_COLORS = {
    "neutral": (200, 200, 200),
    "happiness": (0, 255, 100),
    "happy": (0, 255, 100),
    "sadness": (255, 150, 0),
    "sad": (255, 150, 0),
    "anger": (0, 0, 255),
    "angry": (0, 0, 255),
    "surprise": (255, 255, 0),
    "fear": (255, 100, 255),
    "disgust": (0, 165, 255),
    "contempt": (0, 100, 255),
}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
emotion_net = None
mp_hands = None
mp_drawing = None

if mp is not None:
    try:
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
    except AttributeError:
        print(
            "Installed mediapipe version is incompatible with this app.\n"
            "Please use mediapipe 0.10.14 in the mood-mirror environment:\n"
            "  conda activate mood-mirror\n"
            "  pip install mediapipe==0.10.14"
        )
        mp = None

INDEX_FINGER_TIP = 8
PALM_LANDMARK_IDS = (0, 1, 5, 9, 13, 17)
MAX_TRAIL_POINTS = 32
FINGER_JOINTS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}


def download_model():
    """Download the ONNX model if it is missing."""
    if os.path.exists(MODEL_PATH):
        return True

    print("Downloading emotion model (one-time, ~35MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")
        return True
    except Exception as exc:
        print(f"Could not download model: {exc}")
        return False


def load_emotion_model():
    """Load the ONNX model into OpenCV DNN."""
    global emotion_net

    if emotion_net is not None:
        return True

    if not download_model():
        return False

    try:
        emotion_net = cv2.dnn.readNetFromONNX(MODEL_PATH)
        emotion_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        emotion_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return True
    except Exception as exc:
        print(f"Could not load model: {exc}")
        return False


def detect_faces(frame):
    """Detect faces and return [x, y, w, h] boxes."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return faces


def predict_emotion(face_img):
    """Predict the dominant emotion for a face crop."""
    if emotion_net is None:
        return "neutral"

    try:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))
        blob = cv2.dnn.blobFromImage(
            resized,
            1.0,
            (64, 64),
            (0, 0, 0),
            swapRB=False,
        )
        emotion_net.setInput(blob)
        scores = emotion_net.forward()[0]
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()
        idx = int(np.argmax(probs))
        return EMOTION_LABELS[idx]
    except Exception:
        return "neutral"


def get_emotion_display(emotion):
    """Get a clean display label for an emotion."""
    return EMOTION_MAP.get(emotion.lower(), ("Unknown", "❓"))


def get_emotion_color(emotion):
    """Get the color associated with an emotion."""
    return EMOTION_COLORS.get(emotion.lower(), (0, 200, 0))


def _load_font(size):
    """Load a font that can render text and emoji when available."""
    font_paths = [
        "C:/Windows/Fonts/seguiemj.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Apple Color Emoji.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_label(frame, x, y, text, bg_color, text_color):
    """Draw a compact label chip above a face box."""
    label_font = _load_font(24)
    pad_x = 12
    pad_y = 10

    label_img = Image.new("RGB", (1, 1))
    label_draw = ImageDraw.Draw(label_img)
    bbox = label_draw.textbbox((0, 0), text, font=label_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    box_w = text_w + pad_x * 2
    box_h = text_h + pad_y * 2
    x1 = max(0, x)
    y1 = max(0, y - box_h - 10)
    x2 = min(frame.shape[1], x1 + box_w)
    y2 = min(frame.shape[0], y1 + box_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(frame_pil)
    draw.text((x1 + pad_x, y1 + pad_y - 1), text, fill=text_color, font=label_font)
    frame[:] = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)


def draw_emotion_overlay(frame, x, y, w, h, emotion):
    """Render a simple professional face box and mood label."""
    mood_text, emoji = get_emotion_display(emotion)
    box_color = (0, 200, 0)
    label_color = get_emotion_color(emotion)
    text_color = (255, 255, 255)

    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
    _draw_label(
        frame,
        x,
        y,
        f"{emoji} {mood_text}",
        label_color,
        text_color,
    )


def analyze_faces(frame, cached_emotions=None, should_analyze=True):
    """Detect faces and optionally reuse cached emotions."""
    faces = detect_faces(frame)
    emotions = list(cached_emotions or [])

    if should_analyze:
        emotions = []
        for (x, y, w, h) in faces:
            face_crop = frame[y:y + h, x:x + w]
            emotion = predict_emotion(face_crop) if face_crop.size > 0 else "neutral"
            emotions.append(emotion)

    emotions = emotions[:len(faces)]
    emotions.extend(["neutral"] * (len(faces) - len(emotions)))
    return faces, emotions


def process_frame(frame, cached_emotions=None, should_analyze=True):
    """Annotate a frame and return the frame, faces, and emotions."""
    faces, emotions = analyze_faces(
        frame,
        cached_emotions=cached_emotions,
        should_analyze=should_analyze,
    )

    for i, (x, y, w, h) in enumerate(faces):
        draw_emotion_overlay(frame, x, y, w, h, emotions[i])

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (16, 32),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return frame, faces, emotions


def _landmark_to_point(landmark, frame_shape):
    """Convert a normalized landmark to pixel coordinates."""
    frame_h, frame_w = frame_shape[:2]
    x = int(landmark.x * frame_w)
    y = int(landmark.y * frame_h)
    return x, y


def _get_palm_center(hand_landmarks, frame_shape):
    """Approximate the palm center from a few stable palm landmarks."""
    points = [
        _landmark_to_point(hand_landmarks.landmark[idx], frame_shape)
        for idx in PALM_LANDMARK_IDS
    ]
    xs, ys = zip(*points)
    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))


def _draw_trail(frame, points, color=(0, 255, 0)):
    """Draw a smooth line that follows recent movement."""
    if len(points) < 2:
        return

    for i in range(1, len(points)):
        thickness = max(2, int(6 - (i / len(points)) * 3))
        cv2.line(frame, points[i - 1], points[i], color, thickness, cv2.LINE_AA)


def _is_finger_up(hand_landmarks, tip_idx, pip_idx):
    """Treat a finger as raised when its tip is above its joint."""
    tip = hand_landmarks.landmark[tip_idx]
    pip = hand_landmarks.landmark[pip_idx]
    return tip.y < pip.y


def _dedupe_points(points, min_distance=6):
    """Drop very-nearby points so shape analysis is more stable."""
    if not points:
        return []

    deduped = [points[0]]
    for point in points[1:]:
        if np.hypot(point[0] - deduped[-1][0], point[1] - deduped[-1][1]) >= min_distance:
            deduped.append(point)
    return deduped


def _classify_shape(points):
    """Recognize a rough stroke as a simple geometric shape."""
    filtered_points = _dedupe_points(points)
    if len(filtered_points) < 12:
        return None, None

    contour = np.array(filtered_points, dtype=np.int32).reshape((-1, 1, 2))
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 80:
        return None, None

    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    area = abs(cv2.contourArea(contour))
    if area < 900:
        return None, None

    if len(approx) == 3:
        return "triangle", approx.reshape(-1, 2)

    if len(approx) == 4:
        x, y, w, h = cv2.boundingRect(approx)
        if w > 0 and h > 0:
            return "rectangle", np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])

    circularity = 4 * np.pi * area / (perimeter * perimeter)
    if circularity > 0.65:
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius > 20:
            return "circle", (int(cx), int(cy), int(radius))

    return None, None


def _draw_recognized_shape(canvas, shape_name, shape_data, color=(0, 255, 0)):
    """Render a clean geometric shape on the drawing canvas."""
    if shape_name == "triangle":
        cv2.polylines(
            canvas,
            [np.array(shape_data, dtype=np.int32).reshape((-1, 1, 2))],
            True,
            color,
            6,
            cv2.LINE_AA,
        )
    elif shape_name == "rectangle":
        cv2.polylines(
            canvas,
            [np.array(shape_data, dtype=np.int32).reshape((-1, 1, 2))],
            True,
            color,
            6,
            cv2.LINE_AA,
        )
    elif shape_name == "circle":
        center_x, center_y, radius = shape_data
        cv2.circle(canvas, (center_x, center_y), radius, color, 6, cv2.LINE_AA)


class HandTracker:
    """Track hand landmarks, use index finger as a pen, and clear on open palm."""

    def __init__(self, max_num_hands=2, trail_length=MAX_TRAIL_POINTS):
        self.available = mp_hands is not None
        self.trail_length = trail_length
        self.max_num_hands = max_num_hands
        self.palm_trails = [deque(maxlen=trail_length) for _ in range(max_num_hands)]
        self.last_draw_points = [None] * max_num_hands
        self.stroke_points = [[] for _ in range(max_num_hands)]
        self.hands = None
        self.canvas = None
        self.clear_latched = False
        self.last_shape_name = ""

        if self.available:
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def process(self, frame):
        """Annotate the frame with hand landmarks and canvas-style drawing."""
        if not self.available or self.hands is None:
            cv2.putText(
                frame,
                "Hand tracking disabled: install mediapipe",
                (16, 64),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )
            return frame

        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)

        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detected_hands = results.multi_hand_landmarks or []
        should_clear = False

        for i, trail in enumerate(self.palm_trails):
            if i >= len(detected_hands):
                trail.clear()
                self._finalize_stroke(i)
                self.last_draw_points[i] = None

        for i, hand_landmarks in enumerate(detected_hands[: self.max_num_hands]):
            index_point = _landmark_to_point(
                hand_landmarks.landmark[INDEX_FINGER_TIP],
                frame.shape,
            )
            palm_point = _get_palm_center(hand_landmarks, frame.shape)
            index_up = _is_finger_up(hand_landmarks, *FINGER_JOINTS["index"])
            middle_up = _is_finger_up(hand_landmarks, *FINGER_JOINTS["middle"])
            ring_up = _is_finger_up(hand_landmarks, *FINGER_JOINTS["ring"])
            pinky_up = _is_finger_up(hand_landmarks, *FINGER_JOINTS["pinky"])

            draw_mode = index_up and not middle_up and not ring_up and not pinky_up
            clear_mode = index_up and middle_up and ring_up and pinky_up

            self.palm_trails[i].append(palm_point)

            if clear_mode:
                should_clear = True
                self._finalize_stroke(i)
                self.last_draw_points[i] = None
            elif draw_mode:
                previous_point = self.last_draw_points[i]
                if previous_point is not None:
                    cv2.line(
                        self.canvas,
                        previous_point,
                        index_point,
                        (0, 255, 0),
                        6,
                        cv2.LINE_AA,
                    )
                self.stroke_points[i].append(index_point)
                self.last_draw_points[i] = index_point
            else:
                self._finalize_stroke(i)
                self.last_draw_points[i] = None

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(80, 220, 80), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(40, 160, 255), thickness=2),
            )

            _draw_trail(frame, list(self.palm_trails[i]), color=(0, 220, 120))

            cv2.circle(frame, index_point, 8, (0, 255, 0), -1)
            cv2.circle(frame, palm_point, 10, (0, 220, 120), 2)

            if draw_mode:
                status = "Draw mode: raise only index finger"
                status_color = (0, 255, 0)
            elif clear_mode:
                status = "Clear mode: open palm detected"
                status_color = (0, 220, 255)
            elif self.last_shape_name:
                status = f"Recognized: {self.last_shape_name}"
                status_color = (80, 255, 160)
            else:
                status = "Tracking palm movement"
                status_color = (240, 240, 240)

            cv2.putText(
                frame,
                f"Hand {i + 1}: {status}",
                (16, 96 + i * 28),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                status_color,
                1,
                cv2.LINE_AA,
            )

        if should_clear and not self.clear_latched:
            self.canvas[:] = 0
            self.last_shape_name = ""
            self.stroke_points = [[] for _ in range(self.max_num_hands)]
            self.clear_latched = True
        elif not should_clear:
            self.clear_latched = False

        return cv2.addWeighted(frame, 1.0, self.canvas, 1.0, 0.0)

    def _finalize_stroke(self, hand_index):
        """Replace rough strokes with clean shapes when recognized."""
        points = self.stroke_points[hand_index]
        self.stroke_points[hand_index] = []
        if len(points) < 12:
            return

        shape_name, shape_data = _classify_shape(points)
        if shape_name is None:
            return

        contour = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            self.canvas,
            [contour],
            False,
            (0, 0, 0),
            12,
            cv2.LINE_AA,
        )
        _draw_recognized_shape(self.canvas, shape_name, shape_data)
        self.last_shape_name = shape_name.title()

    def close(self):
        """Release MediaPipe resources."""
        if self.hands is not None:
            self.hands.close()


def main():
    if not load_emotion_model():
        print("Emotion model failed. Exiting.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Emotion detection started. Press 'q' to quit, 's' to save snapshot.")

    frame_count = 0
    last_emotions = []
    analyze_interval = 3
    hand_tracker = HandTracker()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        frame_count += 1
        frame, faces, last_emotions = process_frame(
            frame,
            cached_emotions=last_emotions,
            should_analyze=(frame_count % analyze_interval == 0),
        )
        frame = hand_tracker.process(frame)

        cv2.imshow("Emotion + Hand Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite("snapshot.jpg", frame)
            print("Snapshot saved as snapshot.jpg")

    cap.release()
    hand_tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
