import os
import cv2
import time

DATA_DIR = "./data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 12
dataset_size = 100

# Ubah angka 2 ke 0 atau 1 jika kamera tidak terbuka
cap = cv2.VideoCapture(0)

for j in range(number_of_classes):
    if not os.path.exists(os.path.join(DATA_DIR, str(j))):
        os.makedirs(os.path.join(DATA_DIR, str(j)))

    print("Collecting data for class {}".format(j))

    # --- BAGIAN 1: MENUNGGU INPUT USER ---
    while True:
        ret, frame = cap.read()
        cv2.putText(
            frame,
            f'Class {j}: Press "Q" to start timer!',
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("frame", frame)
        if cv2.waitKey(25) == ord("q"):
            break

    # --- BAGIAN 2: TIMER COUNTDOWN 3 DETIK ---
    for i in range(3, 0, -1):
        start_time = time.time()
        while time.time() - start_time < 1:  # Tunggu 1 detik
            ret, frame = cap.read()
            # Tampilkan angka hitung mundur yang besar di tengah layar
            cv2.putText(
                frame,
                str(i),
                (300, 300),
                cv2.FONT_HERSHEY_SIMPLEX,
                5,
                (0, 0, 255),
                10,
                cv2.LINE_AA,
            )
            cv2.imshow("frame", frame)
            cv2.waitKey(1)

    # --- BAGIAN 3: PENGAMBILAN DATA ---
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        cv2.putText(
            frame,
            f"Capturing: {counter}/{dataset_size}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("frame", frame)
        cv2.waitKey(25)
        cv2.imwrite(os.path.join(DATA_DIR, str(j), "{}.jpg".format(counter)), frame)
        counter += 1

cap.release()
cv2.destroyAllWindows()
