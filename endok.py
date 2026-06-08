from flask import Flask, render_template, request
import numpy as np
import cv2
import pickle
import os

app = Flask(__name__)

# Muat model KNN
with open('knn_model.pkl', 'rb') as file:
    knn = pickle.load(file)
    print(type(knn))

# Fungsi untuk memproses gambar
def proses_gambar_baru(img_path):
    ukuran_baru = (400, 400)
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, ukuran_baru)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY_INV)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    R = img_resized[:,:,2]
    G = img_resized[:,:,1]
    B = img_resized[:,:,0]

    R[bw == 0] = 0
    G[bw == 0] = 0
    B[bw == 0] = 0

    Red = np.sum(R) / np.sum(bw)
    Green = np.sum(G) / np.sum(bw)
    Blue = np.sum(B) / np.sum(bw)

    HSV = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    Hue = np.sum(HSV[:,:,0]) / np.sum(bw)
    Saturation = np.sum(HSV[:,:,1]) / np.sum(bw)
    Value = np.sum(HSV[:,:,2]) / np.sum(bw)

    return [Red, Green, Blue, Hue, Saturation, Value]

@app.route("/", methods=["GET", "POST"])
def index():
    grade = ""
    rgb_nilai = ""
    hsv_nilai = ""

    if request.method == "POST":
        img_file = request.files['image']

        # Tentukan jalur direktori uploads dan buat direktori jika belum ada
        uploads_dir = os.path.join(os.getcwd(), 'uploads')
        if not os.path.exists(uploads_dir):
            os.makedirs(uploads_dir)

        # Simpan file gambar di dalam folder uploads
        img_path = os.path.join(uploads_dir, img_file.filename)
        img_file.save(img_path)

        # Proses gambar dan prediksi grade
        fitur_baru = proses_gambar_baru(img_path)
        prediksi_grade = knn.predict([fitur_baru])

        grade = prediksi_grade[0]
        rgb_nilai = f"R={fitur_baru[0]:.2f}, G={fitur_baru[1]:.2f}, B={fitur_baru[2]:.2f}"
        hsv_nilai = f"H={fitur_baru[3]:.2f}, S={fitur_baru[4]:.2f}, V={fitur_baru[5]:.2f}"

    return render_template("index.html", grade=grade, rgb=rgb_nilai, hsv=hsv_nilai)

if __name__ == "__main__":
    app.run(debug=True) 