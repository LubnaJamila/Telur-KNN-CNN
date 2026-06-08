from flask import Flask, Blueprint, request, jsonify, render_template
import tensorflow as tf
from keras.models import load_model
import numpy as np
from keras.preprocessing import image
import os
import cv2
import io
from rembg import remove
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(filename='log.txt', level=logging.DEBUG, format='%(asctime)s - %(message)s')

# Blueprint untuk CNN
cnn_route = Blueprint('cnn', __name__)

# Path ke model TFLite
tflite_model_path_kebersihan = 'model_kebersihan.tflite'
tflite_model_path_keretakan = 'model_keretakan.tflite'

# Load model TFLite untuk keretakan
try:
    interpreter_keretakan = tf.lite.Interpreter(model_path=tflite_model_path_keretakan)
    interpreter_keretakan.allocate_tensors()
    logging.debug("Model keretakan berhasil dimuat.")
except Exception as e:
    logging.error(f"Error loading TFLite model keretakan: {e}")

# Load model TFLite untuk kebersihan
try:
    interpreter_kebersihan = tf.lite.Interpreter(model_path=tflite_model_path_kebersihan)
    interpreter_kebersihan.allocate_tensors()
    logging.debug("Model kebersihan berhasil dimuat.")
except Exception as e:
    logging.error(f"Error loading TFLite model kebersihan: {e}")

# Mendapatkan indeks input dan output dari model
input_details_keretakan = interpreter_keretakan.get_input_details()
output_details_keretakan = interpreter_keretakan.get_output_details()

input_details_kebersihan = interpreter_kebersihan.get_input_details()
output_details_kebersihan = interpreter_kebersihan.get_output_details()

# Kategori kebersihan dan keretakan
kebersihan_categories = ['bersih', 'kotor', 'sedikit']
keretakan_categories = ['normal', 'pecah']

# Fungsi klasifikasi gambar dengan TFLite
def classify_image_tflite(img_path, interpreter, input_details, output_details, categories):
    try:
        logging.debug(f"Memproses gambar: {img_path}")
        # Muat dan proses gambar
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img).astype(np.uint8)
        img_array = np.expand_dims(img_array, axis=0)

        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], img_array)

        # Jalankan model
        interpreter.invoke()

        # Ambil output tensor
        output_data = interpreter.get_tensor(output_details[0]['index'])
        probabilities = np.squeeze(output_data)

        # Hasil klasifikasi
        result = {
            "label": categories[np.argmax(probabilities)],
            "probabilities": probabilities.tolist(),
            "img_path": img_path
        }
        logging.debug(f"Prediksi untuk {img_path}: {result}")
        return result
    except Exception as e:
        logging.error(f"Error klasifikasi gambar {img_path}: {e}")
        return {"error": str(e)}

# Fungsi utama untuk klasifikasi gambar satu per satu
def process_image_and_classify(img_path):
    try:
        # Klasifikasi keretakan
        logging.info("Memulai klasifikasi keretakan.")
        keretakan_result = classify_image_tflite(
            img_path=img_path,
            interpreter=interpreter_keretakan,
            input_details=input_details_keretakan,
            output_details=output_details_keretakan,
            categories=keretakan_categories
        )

        # Jika ada error, berhenti
        if "error" in keretakan_result:
            logging.error("Gagal pada proses klasifikasi keretakan.")
            return {"error": "Klasifikasi keretakan gagal."}

        # Jika sukses, lanjutkan ke klasifikasi kebersihan
        logging.info("Klasifikasi keretakan selesai. Memulai klasifikasi kebersihan.")
        kebersihan_result = classify_image_tflite(
            img_path=img_path,
            interpreter=interpreter_kebersihan,
            input_details=input_details_kebersihan,
            output_details=output_details_kebersihan,
            categories=kebersihan_categories
        )

        # Jika ada error, kembalikan hasil keretakan dengan error kebersihan
        if "error" in kebersihan_result:
            logging.error("Gagal pada proses klasifikasi kebersihan.")
            return {
                "keretakan": keretakan_result,
                "kebersihan": {"error": "Klasifikasi kebersihan gagal."}
            }

        # Kembalikan hasil lengkap jika kedua proses berhasil
        return {
            "keretakan": keretakan_result,
            "kebersihan": kebersihan_result
        }

    except Exception as e:
        logging.error(f"Error dalam pipeline klasifikasi: {e}")
        return {"error": str(e)}
    


        
        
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

    return img_path, final_img_path, convolved_img_path, relu_img_path,

@cnn_route.route('/', methods=['GET', 'POST'])
def index():
    debug_message = ""
    if request.method == 'POST':
        if 'my_images' not in request.files:
            logging.warning("Tidak ada file yang diunggah.")
            return render_template('endok.html', error="Tidak ada file yang diunggah")

        files = request.files.getlist('my_images')
        if not files or all(file.filename == '' for file in files):
            logging.warning("Tidak ada file yang dipilih.")
            return render_template('endok.html', error="Tidak ada file yang dipilih")

        # Batasi maksimal hanya 2 file dalam satu waktu
        if len(files) > 2:
            logging.warning("Terlalu banyak file yang diunggah.")
            return render_template('endok.html', error="Unggah maksimal 2 file dalam satu waktu.")

        results = []  # Menyimpan hasil untuk semua gambar yang diproses

        # Proses file satu per satu secara berurutan
        for file in files:
            logging.info(f"Memproses file: {file.filename}")
            try:
                # Proses gambar
                img_path, cropped_img_path, convolved_img_path, relu_img_path, pooled_img_path = process_image(file)
                result = process_image_and_classify(cropped_img_path)

                # Tambahkan jalur gambar hasil pemrosesan ke result
                result.update({
                    'original_img_path': img_path,
                    'cropped_img_path': cropped_img_path,
                    'convolved_img_path': convolved_img_path,
                    'relu_img_path': relu_img_path,
                    'pooled_img_path': pooled_img_path
                })

                # Simpan hasil tiap gambar
                results.append(result)
            except Exception as e:
                logging.error(f"Error saat memproses file {file.filename}: {e}")
                return render_template('endok.html', error=f"Terjadi kesalahan saat memproses file {file.filename}")
                
         
        return render_template('cnn/cnn_lengkap.html', results=results, debug_message="")

    return render_template('cnn/cnn_lengkap.html', debug_message=debug_message)
