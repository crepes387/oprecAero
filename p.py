import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#setup mediapipe
model_path = 'hand_landmarker.task'
BaseOption = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOption = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

hands = []
def print_result(output, frame): #fungsi untuk menjalankan output
    global hands
    if output.hand_landmarks: #mengetahui apakah ada tangan terdeteksi
        hands = output.hand_landmarks
        draw_circle(hands, frame)
    else:
        hands = []

coordinate = []
hands_loc = []
def draw_circle(list, frame):
    global coordinate, hands_loc
    hands_loc.clear()
    for hand in list:
        for i, landmark in enumerate(hand):
            image_height, image_width,_ = frame.shape
            x = int(image_width * landmark.x)
            y = int(image_height * landmark.y)
            coordinate.append((x,y))
        hands_loc.append(coordinate.copy())
        coordinate.clear()
    line(hands_loc, frame)

def line(list, frame):
    line_1, line_2, line_3 = [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 17, 18, 19, 20]
    line_4, line_5, line_6 = [9, 10, 11, 12], [13, 14, 15, 16], [5, 9, 13, 17]
    for hand in list:
        for i in range(4):
            cv2.line(frame, hand[line_1[i]], hand[line_1[i+1]], (255, 0, 0), 10)
            cv2.line(frame, hand[line_2[i]], hand[line_2[i + 1]], (255, 0, 0), 10)
            cv2.line(frame, hand[line_3[i]], hand[line_3[i + 1]], (255, 0, 0), 10)
        for i in range(3):
            cv2.line(frame, hand[line_4[i]], hand[line_4[i+1]], (255, 0, 0), 10)
            cv2.line(frame, hand[line_5[i]], hand[line_5[i + 1]], (255, 0, 0), 10)
            cv2.line(frame, hand[line_6[i]], hand[line_6[i + 1]], (255, 0, 0), 10)
        for i in hand:
            cv2.circle(frame, i, 10, (0, 255, 0), -1)

options = HandLandmarkerOption(
    base_options=BaseOption(model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

def main():
    with HandLandmarker.create_from_options(options) as Landmarker:
        cap = cv2.VideoCapture(0)
        timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        while cap.isOpened():
            _, frame = cap.read()

            mp_image = mp.Image(image_format= mp.ImageFormat.SRGB, data=frame)
            result = Landmarker.detect_for_video(mp_image, timestamp)
            timestamp+=1
            print_result(result, frame)

            cv2.imshow("hand tracking", frame)
            key = cv2.waitKey(1)
            if key == 27:
                break
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()