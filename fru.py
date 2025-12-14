import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import os

# ----------------------------
# INIT
# ----------------------------
cap = cv2.VideoCapture(0)

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
draw = mp.solutions.drawing_utils

face_mesh = mp_face.FaceMesh(max_num_faces=1)
hands = mp_hands.Hands(max_num_hands=1)

movement_history = deque(maxlen=8)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------
# LOAD VEGETABLE IMAGES
# ----------------------------
VEG_IMAGES = {
    "NOSE": cv2.imread(os.path.join(BASE_DIR, "carrot.png"), cv2.IMREAD_UNCHANGED),
    "EAR": cv2.imread(os.path.join(BASE_DIR, "brinjal.png"), cv2.IMREAD_UNCHANGED),
    "FOREHEAD": cv2.imread(os.path.join(BASE_DIR, "broccoli.png"), cv2.IMREAD_UNCHANGED),
    "CHEEK": cv2.imread(os.path.join(BASE_DIR, "ginger.png"), cv2.IMREAD_UNCHANGED),
    "CHIN": cv2.imread(os.path.join(BASE_DIR, "beetroot.png"), cv2.IMREAD_UNCHANGED),
    "LIPS": cv2.imread(os.path.join(BASE_DIR, "onion.png"), cv2.IMREAD_UNCHANGED),
}

# ----------------------------
# FACE LANDMARK MAP
# ----------------------------
FACE_POINTS = {
    "NOSE": 1,
    "FOREHEAD": 10,
    "CHIN": 152,
    "LIPS": 13,
    "LEFT_CHEEK": 234,
    "RIGHT_CHEEK": 454
}

# ----------------------------
# FUNCTIONS
# ----------------------------
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def detect_rubbing(movements):
    if len(movements) < 6:
        return False
    diffs = [abs(movements[i][0] - movements[i-1][0]) for i in range(1, len(movements))]
    return sum(diffs) > 60


def overlay_image(bg, overlay, x, y, size=70):
    overlay = cv2.resize(overlay, (size, size))
    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+size, x:x+size, c] = (
                alpha * overlay[:, :, c] +
                (1 - alpha) * bg[y:y+size, x:x+size, c]
            )


# ----------------------------
# MAIN LOOP
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_result = face_mesh.process(rgb)
    hand_result = hands.process(rgb)

    hand_pos = None
    face_landmarks = None

    # Hand detection
    if hand_result.multi_hand_landmarks:
        hand = hand_result.multi_hand_landmarks[0]
        lm = hand.landmark[8]
        hand_pos = (int(lm.x * w), int(lm.y * h))
        movement_history.append(hand_pos)
        draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # Face detection
    if face_result.multi_face_landmarks:
        face_landmarks = face_result.multi_face_landmarks[0].landmark
        draw.draw_landmarks(
            frame,
            face_result.multi_face_landmarks[0],
            mp_face.FACEMESH_TESSELATION,
            landmark_drawing_spec=None
        )

    # ----------------------------
    # REGION CHECK + OVERLAY
    # ----------------------------
    if hand_pos and face_landmarks and detect_rubbing(movement_history):

        for region, idx in FACE_POINTS.items():
            fx = int(face_landmarks[idx].x * w)
            fy = int(face_landmarks[idx].y * h)

            if distance(hand_pos, (fx, fy)) < 60:

                if region == "LEFT_CHEEK" or region == "RIGHT_CHEEK":
                    veg = VEG_IMAGES["CHEEK"]
                elif region == "FOREHEAD":
                    veg = VEG_IMAGES["FOREHEAD"]
                elif region == "NOSE":
                    veg = VEG_IMAGES["NOSE"]
                elif region == "CHIN":
                    veg = VEG_IMAGES["CHIN"]
                elif region == "LIPS":
                    veg = VEG_IMAGES["LIPS"]
                else:
                    veg = VEG_IMAGES["EAR"]

                overlay_image(frame, veg, fx-35, fy-35)
                cv2.putText(frame, region,
                            (fx-40, fy-50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)

    cv2.imshow("Face Vegetable Mapping", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
