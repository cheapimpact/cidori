import pickle
import cv2
import mediapipe as mp
import numpy as np

# Load model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Gunakan index kamera yang benar (0, 1, atau 2)
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Pastikan max_num_hands=2
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.5, max_num_hands=2)

# Sesuaikan dengan label yang kamu buat di Step 1
labels_dict = {
    0: 'Dragon',
    1: 'Tiger',
    2: 'Dog',
    3: 'Rat',
    4: 'Ram',
    5: 'Horse',
    6: 'Monkey',
    7: 'Bird',
    8: 'Ox',
    9: 'Serpent',
    10: 'Hare',
    11: 'Boar'
}

while True:
    data_aux = []
    x_all = []
    y_all = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        # Gambar landmark di layar
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

        # Proses koordinat untuk prediksi (Maksimal 2 tangan)
        for i in range(2):
            if i < len(results.multi_hand_landmarks):
                hand_landmarks = results.multi_hand_landmarks[i]
                x_ = [lm.x for lm in hand_landmarks.landmark]
                y_ = [lm.y for lm in hand_landmarks.landmark]

                # Simpan untuk bounding box gabungan
                x_all.extend(x_)
                y_all.extend(y_)

                min_x, min_y = min(x_), min(y_)
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - min_x)
                    data_aux.append(lm.y - min_y)
            else:
                # Padding jika tangan kedua tidak ada (sama dengan Step 2)
                data_aux.extend([0] * 42)

        # Membuat Bounding Box yang membungkus semua tangan yang terdeteksi
        x1 = int(min(x_all) * W) - 10
        y1 = int(min(y_all) * H) - 10
        x2 = int(max(x_all) * W) + 10
        y2 = int(max(y_all) * H) + 10

        # Prediksi
        prediction = model.predict([np.asarray(data_aux)])
        predicted_character = labels_dict[int(prediction[0])]

        # Visualisasi hasil
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(frame, f"Sign: {predicted_character}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow('HandSign Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()