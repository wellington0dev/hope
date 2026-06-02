import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os
import time

MODEL_PATH = "data/hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Landmark indices
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Baixando modelo hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Modelo baixado.")


def count_fingers(landmarks, is_right):
    fingers_up = []

    thumb_tip_x = landmarks[THUMB_TIP].x
    thumb_ip_x = landmarks[THUMB_IP].x
    if is_right:
        fingers_up.append(thumb_tip_x < thumb_ip_x)
    else:
        fingers_up.append(thumb_tip_x > thumb_ip_x)

    for tip, pip in [
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ]:
        fingers_up.append(landmarks[tip].y < landmarks[pip].y)

    return fingers_up


def classify_gesture(fingers_up):
    thumb, index, middle, ring, pinky = fingers_up
    count = sum(fingers_up)

    # ===== Gestos básicos =====
    if count == 0:
        return "Punho fechado"

    if count == 5:
        return "Mao aberta"

    if thumb and not index and not middle and not ring and not pinky:
        return "Joinha"

    if not thumb and index and not middle and not ring and not pinky:
        return "Apontando"

    if not thumb and index and middle and not ring and not pinky:
        return "Paz / V"

    if thumb and pinky and not index and not middle and not ring:
        return "Shaka"

    if pinky and not thumb and not index and not middle and not ring:
        return "Mindinho"

    if index and middle and ring and pinky and not thumb:
        return "Quatro dedos"

    # ===== Novos gestos =====

    # Rock 🤘
    if index and pinky and not middle and not ring:
        return "Rock"

    # Arminha 🔫
    if thumb and index and not middle and not ring and not pinky:
        return "Arminha"

    # OK 👌
    if thumb and index and middle and ring and pinky:
        return "OK"

    # Três dedos
    if index and middle and ring and not thumb and not pinky:
        return "Tres dedos"

    # Chifrinho 🤘 versão completa
    if thumb and index and pinky and not middle and not ring:
        return "I Love You"

    # Telefone 🤙
    if thumb and pinky and not index and not middle and not ring:
        return "Telefone"

    # Dois dedos diferentes
    if middle and ring and not thumb and not index and not pinky:
        return "Middle + Ring"

    # Número 1
    if count == 1:
        return "Um dedo"

    # Número 2
    if count == 2:
        return "Dois dedos"

    # Número 3
    if count == 3:
        return "Tres dedos"

    # Número 4
    if count == 4:
        return "Quatro dedos"

    return f"{count} dedos"


def draw_landmarks(frame, landmarks, h, w):
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 200, 0), 2)

    for pt in points:
        cv2.circle(frame, pt, 5, (255, 255, 255), -1)
        cv2.circle(frame, pt, 5, (0, 128, 0), 1)


def main():
    download_model()

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Nao foi possivel abrir a camera.")

    start_time = time.time()

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    draw_landmarks(frame, landmarks, h, w)

                    label = handedness[0].category_name
                    is_right = label == "Right"
                    fingers_up = count_fingers(landmarks, is_right)
                    gesture = classify_gesture(fingers_up)

                    wrist = landmarks[WRIST]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)

                    cv2.putText(
                        frame,
                        f"{label}: {gesture}",
                        (cx - 60, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow("Detector de Gestos", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
