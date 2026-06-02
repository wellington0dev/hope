import cv2
import mediapipe as mp
import time
import math
import urllib.request
import os
from collections import deque
import subprocess

# =========================================================
# MODELS
# =========================================================

HAND_MODEL_PATH = "data/hand_landmarker.task"
FACE_MODEL_PATH = "data/face_landmarker.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)

# =========================================================
# DOWNLOAD MODELS
# =========================================================

os.makedirs("data", exist_ok=True)

if not os.path.exists(HAND_MODEL_PATH):
    print("Baixando modelo de mão...")
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)

if not os.path.exists(FACE_MODEL_PATH):
    print("Baixando modelo facial...")
    urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)

# =========================================================
# CONFIG
# =========================================================

SHAKE_HISTORY = 12
MOUTH_DISTANCE_THRESHOLD = 90

VIDEO_COOLDOWN = 5

effect_video_path = "gato.mp4"

# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode

# =========================================================
# HAND DETECTOR
# =========================================================

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# =========================================================
# FACE DETECTOR
# =========================================================

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=FACE_MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
)

# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Nao foi possivel abrir a camera.")

# =========================================================
# LANDMARKS
# =========================================================

WRIST = 0

UPPER_LIP = 13
LOWER_LIP = 14

# =========================================================
# SHAKE TRACKING
# =========================================================

x_history = deque(maxlen=SHAKE_HISTORY)

# =========================================================
# VIDEO CONTROL
# =========================================================

video_active = False
last_trigger_time = 0

mpv_process = None

# =========================================================
# FUNCTIONS
# =========================================================

def distance(x1, y1, x2, y2):
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

def is_shaking():

    if len(x_history) < SHAKE_HISTORY:
        return False

    changes = 0

    for i in range(1, len(x_history) - 1):

        prev = x_history[i] - x_history[i - 1]
        curr = x_history[i + 1] - x_history[i]

        if prev * curr < 0:
            changes += 1

    return changes >= 4

# =========================================================
# MAIN
# =========================================================

start_time = time.time()

with HandLandmarker.create_from_options(hand_options) as hand_detector, \
     FaceLandmarker.create_from_options(face_options) as face_detector:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        timestamp_ms = int((time.time() - start_time) * 1000)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # =================================================
        # FACE DETECTION
        # =================================================

        face_result = face_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        mouth_x = None
        mouth_y = None

        if face_result.face_landmarks:

            face_landmarks = face_result.face_landmarks[0]

            upper_lip = face_landmarks[UPPER_LIP]
            lower_lip = face_landmarks[LOWER_LIP]

            mouth_x = int(((upper_lip.x + lower_lip.x) / 2) * w)
            mouth_y = int(((upper_lip.y + lower_lip.y) / 2) * h)

            cv2.circle(
                frame,
                (mouth_x, mouth_y),
                8,
                (255, 0, 0),
                -1
            )

        # =================================================
        # HAND DETECTION
        # =================================================

        shaking = False

        hand_result = hand_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if hand_result.hand_landmarks:

            hand_landmarks = hand_result.hand_landmarks[0]

            wrist = hand_landmarks[WRIST]

            wrist_x = int(wrist.x * w)
            wrist_y = int(wrist.y * h)

            # desenhar landmarks
            for landmark in hand_landmarks:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # wrist
            cv2.circle(
                frame,
                (wrist_x, wrist_y),
                10,
                (0, 0, 255),
                -1
            )

            # =================================================
            # SHAKE DETECTION
            # =================================================

            x_history.append(wrist_x)

            shaking = is_shaking()

            if shaking:

                cv2.putText(
                    frame,
                    "SHAKING",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    3
                )

            # =================================================
            # MOUTH DISTANCE
            # =================================================

            if mouth_x is not None:

                dist = distance(
                    wrist_x,
                    wrist_y,
                    mouth_x,
                    mouth_y
                )

                hand_near_mouth = (
                    dist < MOUTH_DISTANCE_THRESHOLD
                )

                cv2.line(
                    frame,
                    (wrist_x, wrist_y),
                    (mouth_x, mouth_y),
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Distance: {int(dist)}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2
                )

                if hand_near_mouth:

                    cv2.putText(
                        frame,
                        "HAND NEAR MOUTH",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 0, 255),
                        3
                    )

                # =================================================
                # VIDEO TRIGGER
                # =================================================

                current_time = time.time()

                if (shaking
                    and not video_active
                    and current_time - last_trigger_time > VIDEO_COOLDOWN
                ):

                    video_active = True
                    last_trigger_time = current_time

                    # evita múltiplos players
                    if (
                        mpv_process is None
                        or mpv_process.poll() is not None
                    ):

                        mpv_process = subprocess.Popen([
                            "mpv",
                            "--force-window=yes",
                            "--ontop",
                            "--geometry=30%x30%+100+100",
                            "--autofit=800x450",
                            "--no-border",
                            effect_video_path
                        ])

        # =================================================
        # FECHAR VIDEO SE PAROU DE BALANCAR / MAO SUMIU
        # =================================================

        if not shaking:
            if mpv_process is not None and mpv_process.poll() is None:
                mpv_process.terminate()
                mpv_process = None
                video_active = False

        # =================================================
        # SHOW
        # =================================================

        cv2.imshow("Gesture Video Trigger", frame)

        key = cv2.waitKey(1)

        if key == 27:
            break

# =========================================================
# CLEANUP
# =========================================================

cap.release()

cv2.destroyAllWindows()