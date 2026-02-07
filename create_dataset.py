import os
import pickle
import mediapipe as mp
import cv2

mp_hands = mp.solutions.hands
# Set max_num_hands=2 agar MediaPipe mencari dua tangan
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3, max_num_hands=2)

DATA_DIR = './data'

data = []
labels = []

for dir_ in os.listdir(DATA_DIR):
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):
        data_aux = []
        img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            # Ambil maksimal 2 tangan saja
            for hand_idx in range(2):
                if hand_idx < len(results.multi_hand_landmarks):
                    # Jika tangan terdeteksi (Tangan 1 atau Tangan 2)
                    hand_landmarks = results.multi_hand_landmarks[hand_idx]

                    x_ = [lm.x for lm in hand_landmarks.landmark]
                    y_ = [lm.y for lm in hand_landmarks.landmark]

                    min_x, min_y = min(x_), min(y_)

                    for lm in hand_landmarks.landmark:
                        data_aux.append(lm.x - min_x)
                        data_aux.append(lm.y - min_y)
                else:
                    # Jika tangan kedua TIDAK terdeteksi, isi dengan 0 (Padding)
                    # 21 titik * 2 (x dan y) = 42 angka nol
                    data_aux.extend([0] * 42)

            data.append(data_aux)
            labels.append(dir_)

# Simpan ke pickle
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Selesai! Data berhasil diproses dengan dukungan 2 tangan.")