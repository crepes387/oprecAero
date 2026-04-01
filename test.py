import cv2
import mediapipe as mp
import os
import numpy as np
from fer import FER

# setup coy
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# buat init
detector = FER()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
valid_emotions = ['happy', 'angry', 'neutral', 'surprise']

# init tgn
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

fingers_tips = [4, 8, 12, 16, 20]
fingers_pips = [2, 6, 10, 14, 18]

# ui tulisan di lyr
FONT = cv2.FONT_HERSHEY_SIMPLEX
ALPHA = 0.7

# color palet
COLOR_PALETTE = {
    'neutral': {'bg': (40, 40, 40), 'box': (255, 190, 100), 'text': (255, 255, 255)},  # Abu-abu
    'happy': {'bg': (20, 110, 20), 'box': (100, 255, 100), 'text': (255, 255, 255)},  # Hijau
    'angry': {'bg': (20, 20, 110), 'box': (100, 100, 255), 'text': (255, 255, 255)},  # Merah
    'surprise': {'bg': (110, 60, 20), 'box': (255, 180, 100), 'text': (255, 255, 255)},  # Biru
    'default': {'bg': (40, 40, 40), 'box': (255, 190, 100), 'text': (255, 255, 255)}  # Default
}

# landmark tangan
landmark_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=2)
connection_style = mp_drawing.DrawingSpec(color=(220, 220, 220), thickness=2, circle_radius=2)


# ui jg pendukung
def draw_text_with_bg(image, text, position, font, scale, text_color, bg_color, padding=10):
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, 2)
    x, y = position
    overlay = image.copy()
    cv2.rectangle(overlay, (x - padding, y + padding), (x + text_w + padding, y - text_h - padding), bg_color, -1)
    cv2.addWeighted(overlay, ALPHA, image, 1 - ALPHA, 0, image)
    cv2.putText(image, text, (x, y), font, scale, text_color, 2, cv2.LINE_AA)


# kamera
cap = cv2.VideoCapture(0)
cv2.namedWindow("Tour Lab KOMJAR", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Tour Lab KOMJAR", 1280, 720)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    # warna UI berdasarkan emosi
    current_colors = COLOR_PALETTE['default']
    detected_emotion_info = None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) > 0:
        (x, y, w_face, h_face) = faces[0]  # Ambil wajah pertama saja
        face_roi = frame[y:y + h_face, x:x + w_face]
        emotion, score = detector.top_emotion(face_roi)

        if emotion in valid_emotions:
            current_colors = COLOR_PALETTE.get(emotion, COLOR_PALETTE['default'])
            detected_emotion_info = {'emotion': emotion, 'score': score, 'box': (x, y, w_face, h_face)}

    # DETEKSI TANGAN & JARI
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            finger_count = 0
            landmarks = {id: (int(lm.x * w), int(lm.y * h)) for id, lm in enumerate(hand_landmarks.landmark)}
            label = "Kiri" if hand_info.classification[0].label == "Left" else "Kanan"
            palm_facing = landmarks[5][0] < landmarks[17][0] if label == "Kanan" else landmarks[5][0] > landmarks[17][0]
            if (label == "Kanan" and (
            landmarks[4][0] < landmarks[2][0] if palm_facing else landmarks[4][0] > landmarks[2][0])) or \
                    (label == "Kiri" and (
                    landmarks[4][0] > landmarks[2][0] if palm_facing else landmarks[4][0] < landmarks[2][0])):
                finger_count += 1
            for tip_id, pip_id in zip(fingers_tips[1:], fingers_pips[1:]):
                if landmarks[tip_id][1] < landmarks[pip_id][1]:
                    finger_count += 1

            # gambar UI Tangan dengan warna
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, landmark_style,
                                      connection_style)
            x_text, y_text = landmarks[0][0] - 50, landmarks[0][1] - 50
            draw_text_with_bg(frame, f"{label}: {finger_count} Jari", (x_text, y_text), FONT, 0.8,
                              current_colors['text'], current_colors['bg'])

    # ==== GAMBAR PANEL EMOSI & HASILNYA ====
    overlay_panel = frame.copy()
    cv2.rectangle(overlay_panel, (10, 10), (320, 110), current_colors['bg'], -1)
    cv2.addWeighted(overlay_panel, ALPHA, frame, 1 - ALPHA, 0, frame)

    if detected_emotion_info:
        # gambar kotak di wajah
        (x, y, w_face, h_face) = detected_emotion_info['box']
        cv2.rectangle(frame, (x, y), (x + w_face, y + h_face), current_colors['box'], 2)

        # terjemahin si emosi
        emotion = detected_emotion_info['emotion']
        if emotion == "happy":
            emotion_id = "Senang"
        elif emotion == "angry":
            emotion_id = "Marah"
        elif emotion == "neutral":
            emotion_id = "Netral"
        elif emotion == "surprise":
            emotion_id = "Terkejut"

        # tampilinfo di panel
        score = detected_emotion_info['score']
        cv2.putText(frame, f"Emosi   : {emotion_id}", (25, 45), FONT, 0.7, current_colors['text'], 2, cv2.LINE_AA)
        cv2.putText(frame, f"Akurasi : {score * 100:.2f}%", (25, 80), FONT, 0.7, current_colors['text'], 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Wajah tidak terdeteksi", (25, 65), FONT, 0.7, current_colors['text'], 2, cv2.LINE_AA)

    # Frame brok
    cv2.imshow("Tour Lab KOMJAR", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # tkan ESC untuk keluar
        break

cap.release()
cv2.destroyAllWindows()