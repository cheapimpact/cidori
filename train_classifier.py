import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# 1. Load data
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Pastikan data memiliki panjang yang sama (84 fitur)
# Terkadang ada gambar yang gagal diproses MediaPipe, kita filter di sini
data = []
labels = []

for i in range(len(data_dict['data'])):
    if len(data_dict['data'][i]) == 84: # 21 landmarks * 2 koordinat * 2 tangan
        data.append(data_dict['data'][i])
        labels.append(data_dict['labels'][i])

data = np.asarray(data)
labels = np.asarray(labels)

# 2. Split data
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# 3. Inisialisasi & Training Model
# Saya tambahkan n_estimators=100 agar lebih stabil
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# 4. Evaluasi
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'{score * 100:.2f}% of samples were classified correctly!')

# 5. Simpan Model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Model berhasil disimpan sebagai model.p")