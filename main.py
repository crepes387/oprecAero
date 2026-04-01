import cv2
import pygame
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# inisiasi dan setup pygame
pygame.init()
lebar, tinggi = 1920, 1080
window = pygame.display.set_mode((lebar, tinggi))
clock = pygame.time.Clock()  # fps
hitam, putih, biru = (0, 0, 0), (255, 255, 255), (0, 0, 255)

#set up mediapipe
model_path = 'hand_landmarker.task'
BaseOption = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOption = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

#deteksi tangan
landmark = []
def hand_track(result, frame):
    global landmark
    if result.hand_landmarks:
        image_height, image_width,_ = frame.shape
        landmark = result.hand_landmarks[0][8]
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        target = cv2.circle(frame, (x,y), 10, (0,255,0), -1)
        vektor = pygame.Vector2(1920 - x,y)
        return target, vektor
    else:
        return None, None

#konfigurasi mp
options = HandLandmarkerOption(
    base_options=BaseOption(model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

# drone pengejar
speed = 15
def drone(objekX, objekY):
    vektor = pygame.Vector2(objekX, objekY)
    sayapX, sayapY = objekX - 25, objekY - 10  # setting agar sayap berada di atas drone
    badan = pygame.draw.rect(window, hitam, (objekX, objekY, 50, 20))
    sayap = pygame.draw.rect(window, biru, (sayapX, sayapY, 100, 10))
    return badan, sayap, vektor

def main():
    with HandLandmarker.create_from_options(options) as Landmarker:
        objekX, objekY = 300, 300
        cap = cv2.VideoCapture(0)
        timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))

        while True:
            _, frame = cap.read()

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            result = Landmarker.detect_for_video(mp_image, timestamp)
            timestamp += 1
            sasaran, Vt = hand_track(result, frame)

            tombol = pygame.key.get_pressed()
            for event in pygame.event.get():
                if event.type == pygame.QUIT or tombol[pygame.K_ESCAPE]:
                    cap.release()
                    pygame.quit()

            #setup pygame dan opencv
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # agar standar warna menjadi RGB
            frame = np.rot90(frame)
            surface = pygame.surfarray.make_surface(frame) #agar gambar yang diambil lebih luas

            window.blit(surface, (0, 0))  # menaruh kamera di window
            badan, sayap, Vd = drone(objekX, objekY)

            if Vt is not None:

                direction = Vt - Vd
                if direction.length() != 0:
                    direction = direction.normalize()
                    pygame.draw.line(window, (0, 0, 255), (0, 0), (int(Vt.x), int(Vt.y)), 3)
                    pygame.draw.line(window, (0, 255, 0), (0, 0), (int(Vd.x), int(Vd.y)), 3)
                    pygame.draw.line(window, (255, 0, 0), (int(Vt.x), int(Vt.y)), (int(Vd.x), int(Vd.y)), 3)
                    Vd += direction * speed
                objekX, objekY = int(Vd.x), int(Vd.y)

            fps = int(clock.get_fps())
            font = pygame.font.SysFont(None, 30)
            text = font.render(f"FPS: {fps}", True, (255, 255, 255))
            window.blit(text, (10, 10))

            pygame.display.flip()
            clock.tick(60)

if __name__ == '__main__':
    main()