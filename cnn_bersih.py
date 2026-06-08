import matplotlib
matplotlib.use('Agg')  # Mengubah backend Matplotlib untuk menghindari penggunaan Tkinter

from flask import Flask, Blueprint, request, jsonify, render_template
from keras.models import load_model
import numpy as np
from keras.preprocessing import image
import os
import cv2
import io
from rembg import remove
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
from datetime import datetime
import requests

cnn_route_bersih = Blueprint('cnn_bersih', __name__)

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


# Fungsi konvolusi, ReLU, dan max pooling
def convolution2D(image, kernel, stride=1, padding=0):
    if padding > 0:
        image = np.pad(image, ((padding, padding), (padding, padding)), mode='constant')
    
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape
    output_height = (image_height - kernel_height) // stride + 1
    output_width = (image_width - kernel_width) // stride + 1

    if output_height <= 0 or output_width <= 0:
        raise ValueError("Ukuran output konvolusi tidak valid.")
    
    output = np.zeros((output_height, output_width))
    for y in range(0, output_height * stride, stride):
        for x in range(0, output_width * stride, stride):
            output[y // stride, x // stride] = np.sum(image[y:y+kernel_height, x:x+kernel_width] * kernel)
    return output

def relu(matrix):
    return np.maximum(0, matrix)

def max_pooling(image, size=2, stride=2):
    output_height = (image.shape[0] - size) // stride + 1
    output_width = (image.shape[1] - size) // stride + 1

    if output_height <= 0 or output_width <= 0:
        raise ValueError("Ukuran output pooling tidak valid.")
    
    output = np.zeros((output_height, output_width))
    for y in range(0, output_height * stride, stride):
        for x in range(0, output_width * stride, stride):
            output[y // stride, x // stride] = np.max(image[y:y+size, x:x+size])
    return output

def add_white_background(img):
    white_bg = Image.new("RGB", img.size, (255, 255, 255))  # Membuat latar belakang putih
    if img.mode == 'RGBA':
        white_bg.paste(img, mask=img.split()[3])  # Menggunakan mask alpha untuk transparansi
    else:
        white_bg.paste(img)
    return white_bg

def auto_crop_and_remove_background(image_path):
    img = Image.open(image_path)

    # Konversi gambar ke RGBA jika belum
    if img.mode != 'RGBA':
        img = img.convert('RGBA')

    # Hapus latar belakang menggunakan rembg
    image_data = np.array(img)
    output_image = remove(image_data)

    # Hasilkan gambar tanpa latar belakang
    output_img = Image.fromarray(output_image)

    # Tambahkan latar belakang putih ke gambar tanpa latar belakang
    removed_bg_img = add_white_background(output_img)

    # Crop gambar berdasarkan bounding box
    bbox = output_img.getbbox()
    if bbox:
        cropped_img = output_img.crop(bbox)  # Memotong gambar
        cropped_with_white_bg = add_white_background(cropped_img)  # Menambahkan latar belakang putih
        return img, removed_bg_img, cropped_with_white_bg, cropped_with_white_bg
    else:
        # Jika bounding box tidak ditemukan, gunakan gambar asli
        return img, removed_bg_img, None, None

# Fungsi untuk menyimpan dan menampilkan gambar
def save_plot(matrix, title, filename):
    plt.figure()
    plt.imshow(matrix, cmap='viridis')
    plt.title(title)
    plt.colorbar()
    filepath = os.path.join('static/uploads/', filename)
    plt.savefig(filepath)
    plt.close()  # Pastikan plt ditutup setelah menyimpan
    return filepath

def process_image(file):
    # Membaca file gambar
    img_data = file.read()
    img_path = os.path.join('static/', file.filename)

    # Simpan gambar asli (BGR)
    with open(img_path, 'wb') as out:
        out.write(img_data)

    # Menghapus background dan crop gambar
    img, removed_bg_img, cropped_img, cropped_with_white_bg = auto_crop_and_remove_background(img_path)

    # Jika cropping berhasil, gunakan hasil cropping, jika tidak gunakan gambar asli
    final_img = cropped_with_white_bg if cropped_with_white_bg else img
    final_img_path = os.path.join('static/', f'cropped_{file.filename}')
    final_img.save(final_img_path)  # Simpan gambar final

    # Terapkan konvolusi, ReLU, dan max pooling
    kernel = np.array([[1, 0, -1], [0, 1, 0], [-1, 0, 1]])  # Contoh kernel
    convolved_img = convolution2D(np.array(final_img.convert("L")), kernel)  # Gunakan grayscale
    relu_img = relu(convolved_img)
    pooled_img = max_pooling(relu_img)

    # Simpan hasil konvolusi, ReLU, dan max pooling
    convolved_img_path = save_plot(convolved_img, 'Convolution', f'convolved_{file.filename}')
    relu_img_path = save_plot(relu_img, 'ReLU', f'relu_{file.filename}')
    pooled_img_path = save_plot(pooled_img, 'Max Pooling', f'pooled_{file.filename}')

    return img_path, final_img_path, convolved_img_path, relu_img_path, pooled_img_path


@cnn_route_bersih.route('/weight', methods=['POST'])
def receive_weight():
    global current_weight
    try:
        data = request.get_json()
        print("Received weight data:", data)  # Debug print
        
        if 'weight' in data:
            # Pastikan 3 angka di belakang koma
            current_weight = round(float(data['weight']), 3)
            print("Updated current_weight to:", current_weight)  # Debug print
            
            # Log berat ke file (opsional)
            # with open(os.path.join(UPLOAD_FOLDER, 'weight_log.txt'), 'a') as log_file:
            #     log_entry = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: {current_weight} g\n"
            #     log_file.write(log_entry)
            
            return jsonify({
                "status": "success", 
                "weight": current_weight,
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }), 200
        else:
            return jsonify({"status": "error", "message": "No weight value in request"}), 400
    
    except Exception as e:
        print(f"Error in receive_weight: {str(e)}")  # Debug print
        return jsonify({"status": "error", "message": str(e)}), 400


# Update kode di index untuk menangani hasil dengan benar
@cnn_route_bersih.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'my_images' not in request.files:
            return render_template('endok.html', error="Tidak ada file yang diunggah")

        files = request.files.getlist('my_images')
        if not files or all(file.filename == '' for file in files):
            return render_template('endok.html', error="Tidak ada file yang dipilih")

        results = []
        for file in files:
            # Proses gambar
            img_path, cropped_img_path, convolved_img_path, relu_img_path, pooled_img_path = process_image(file)
            
            # Klasifikasi menggunakan gambar yang sudah di-crop
            result = classify_image(cropped_img_path)
            result.update({
                'original_img_path': img_path,
                'cropped_img_path': cropped_img_path,
                'convolved_img_path': convolved_img_path,
                'relu_img_path': relu_img_path,
                'pooled_img_path': pooled_img_path
            })
            results.append(result)

       
        return render_template('cnn/cnn_bersih.html', results=results)

    return render_template('cnn/cnn_bersih.html')


