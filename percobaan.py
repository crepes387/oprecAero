import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

model_path = 'hand_landmarker.task'
BaseOption = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOption = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

options = HandLandmarkerOption(
    base_options=BaseOption(model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

def print_result(List, frame):
    if List.hand_landmarks:
        image_height, image_width,_ = frame.shape
        for hands in List.hand_landmarks:
            for i, Landmark in enumerate(hands):
                x = int(image_width * Landmark.x)
                y = int(image_height * Landmark.y)
                cv2.circle(frame, (x,y), 10, (0,255,0), -1)

def main():
    with HandLandmarker.create_from_options(options) as Landmarker:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            _, frame = cap.read()

            timestamp = int(time.time() * 1000)
            mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data=frame)
            result = Landmarker.detect_for_video(mp_image, timestamp)
            print_result(result, frame)

            cv2.imshow("kamera", frame)
            key = cv2.waitKey(1)
            if key == 27:
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()