from flask import Flask, Blueprint, request, jsonify, render_template
from keras.models import load_model
import numpy as np
from keras.preprocessing import image
import os

cnn_route_retak = Blueprint('cnn_retak', __name__)

current_weight = 0.000
# Memuat model CNN
model_warna = load_model('ketebalanmodel-97.14.keras')
model_kebersihan = load_model('kebersihanmodel-85.86.keras')
model_keretakan = load_model('Retakmodel-100.0.h5')
# Menentukan kategori
warna_categories = ['sedang', 'tebal', 'tipis']
kebersihan_categories = ['bersih', 'kotor', 'sedikit']
keretakan_categories = ['normal', 'pecah']

def classify_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    # Prediksi menggunakan masing-masing model
    warna_probs = model_warna.predict(x)[0]
    kebersihan_probs = model_kebersihan.predict(x)[0]
    keretakan_probs = model_keretakan.predict(x)[0]

    return {
        "warna": warna_categories[np.argmax(warna_probs)],
        "kebersihan": kebersihan_categories[np.argmax(kebersihan_probs)],
        "keretakan": keretakan_categories[np.argmax(keretakan_probs)],
        "img_path": img_path
    }

@cnn_route_retak.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'my_images' not in request.files:
            return render_template('endok.html', error="Tidak ada file yang diunggah")

        files = request.files.getlist('my_images')
        if not files or all(file.filename == '' for file in files):
            return render_template('endok.html', error="Tidak ada file yang dipilih")

        results = []
        for file in files:
            # Simpan gambar asli tanpa proses pemotongan atau penghapusan background
            img_path = os.path.join('static/', file.filename)
            file.save(img_path)

            # Klasifikasi menggunakan gambar yang diunggah
            result = classify_image(img_path)
            result.update({
                'original_img_path': img_path,
            })
            results.append(result)

        return render_template('cnn/cnn_retak.html', results=results)

    return render_template('cnn/cnn_retak.html')
