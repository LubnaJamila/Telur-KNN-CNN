from flask import Blueprint, request, render_template
import pickle
import numpy as np
import cv2
import os
from datetime import datetime
import requests
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
from PIL import Image
from rembg import remove


knn_route_bersih = Blueprint('knn_bersih', __name__)

# Memuat model KNN
with open('model/model_ketebalan_esp_fix.pkl', 'rb') as f:
    model_ketebalan = pickle.load(f)

with open('model/model_glcm_new.pkl', 'rb') as f:
    model_kebersihan = pickle.load(f)

def calculate_average_rgb(image):
    avg_color_per_row = np.average(image, axis=0)
    avg_color = np.average(avg_color_per_row, axis=0)
    return avg_color

def extract_glcm_features(image, distances, angles, levels=64):
    if levels != 256:
        image = (image / 256 * levels).astype('uint8')
    
    glcm = graycomatrix(image, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()

    return glcm[:, :, 0, 0], contrast, correlation, energy, homogeneity, dissimilarity

def visualize_glcm(glcm_matrix, save_path):
    plt.figure(figsize=(6, 6))
    plt.imshow(glcm_matrix, cmap='gray', interpolation='nearest')
    plt.colorbar(label='GLCM Value')
    plt.title('GLCM (0 degree, distance 1)')
    plt.xlabel('Pixel Value')
    plt.ylabel('Pixel Value')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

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

def proses_gambar(img_path, filename):
    original_img, removed_bg_img, cropped_img, bg_putih_img = auto_crop_and_remove_background(img_path)

    # Konversi ke RGB
    if original_img.mode == 'RGBA':
        original_img = original_img.convert('RGB')
    if removed_bg_img.mode == 'RGBA':
        removed_bg_img = removed_bg_img.convert('RGB')
    if cropped_img and cropped_img.mode == 'RGBA':
        cropped_img = cropped_img.convert('RGB')

    # Gunakan cropped image jika tersedia, jika tidak gunakan gambar asli
    if cropped_img:
        img_array = np.array(cropped_img)
    else:
        img_array2 = np.array(original_img)

    # Resize gambar
    image_resize = cv2.resize(img_array, (200, 200))
    image_resize_glcm = cv2.resize(img_array, (128, 128))

    # Proses denoise
    denoised_image = cv2.fastNlMeansDenoisingColored(image_resize, None, 10, 10, 10, 21)
    denoised_image_rgb = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2RGB)

    # Hitung rata-rata RGB
    average_rgb = calculate_average_rgb(denoised_image_rgb)

    # Konversi ke grayscale untuk GLCM
    gray_img = cv2.cvtColor(image_resize_glcm, cv2.COLOR_BGR2GRAY)

    # Ekstraksi fitur GLCM
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm_matrix, contrast, correlation, energy, homogeneity, dissimilarity = extract_glcm_features(gray_img, distances, angles)

    # Simpan hasil ke direktori
    output_dir = 'static/outputs'
    os.makedirs(output_dir, exist_ok=True)

    # Jalur penyimpanan
    original_img_path = os.path.join(output_dir, f'original_img_{filename}.jpg')
    removed_bg_img_path = os.path.join(output_dir, f'removed_bg_img_{filename}.jpg')
    grayscale_img_path = os.path.join(output_dir, f'grayscale_img_{filename}.jpg')
    glcm_img_path = os.path.join(output_dir, f'glcm_img_{filename}.jpg')
    denoised_img_path = os.path.join(output_dir, f'denoised_img_{filename}.jpg')

    # Simpan gambar
    original_img.save(original_img_path)
    removed_bg_img.save(removed_bg_img_path)
    cv2.imwrite(grayscale_img_path, gray_img)
    cv2.imwrite(denoised_img_path, cv2.cvtColor(denoised_image, cv2.COLOR_BGR2RGB))
    visualize_glcm(glcm_matrix, glcm_img_path)

    return average_rgb, contrast, correlation, energy, homogeneity, dissimilarity, grayscale_img_path, original_img, removed_bg_img, denoised_image_rgb, gray_img, glcm_matrix, cropped_img, bg_putih_img


@knn_route_bersih.route('/', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        upload_dir = os.path.join('static', 'uploads')
        os.makedirs(upload_dir, exist_ok=True)

        files = request.files.getlist('image')  # Mengambil beberapa file

        results = []  # Inisialisasi list hasil

        for file in files:
            filename = file.filename
            img_path = os.path.join(upload_dir, filename)
            file.save(img_path)

            # Proses gambar untuk masing-masing gambar
            average_rgb, contrast, correlation, energy, homogeneity, dissimilarity, grayscale_img_path, original_img, removed_bg_img, denoised_image_rgb, gray_img, glcm_matrix, cropped_img, bg_putih_img = proses_gambar(img_path, filename)

            # Prediksi ketebalan dan kebersihan menggunakan model
            input_data_ketebalan = np.array([[average_rgb[2], average_rgb[1], average_rgb[0]]])  # RGB
            ketebalan_prediction = model_ketebalan.predict(input_data_ketebalan)

            input_data_kebersihan = np.array([[contrast, correlation, energy, homogeneity, dissimilarity]])
            kebersihan_prediction = model_kebersihan.predict(input_data_kebersihan)

            # Menambahkan hasil ke dalam list results
            results.append({
                'ketebalan_prediction': ketebalan_prediction[0],
                'kebersihan_prediction': kebersihan_prediction[0],
                'average_rgb': average_rgb,
                'contrast': contrast,
                'correlation': correlation,
                'energy': energy,
                'homogeneity': homogeneity,
                'dissimilarity': dissimilarity,
                'original_img': f'outputs/original_img_{filename}.jpg',
                'removed_bg_img': f'outputs/removed_bg_img_{filename}.jpg',
                'grayscale_img': f'outputs/grayscale_img_{filename}.jpg',
                'glcm_img': f'outputs/glcm_img_{filename}.jpg',
                'denoised_img': f'outputs/denoised_img_{filename}.jpg',
            })

            # Visualisasikan GLCM untuk gambar ini
            visualize_glcm(glcm_matrix, grayscale_img_path)

        # Sekarang kita memiliki hasil untuk semua gambar di dalam list `results`
        # Akses elemen pertama di results (misalnya hasil gambar pertama) jika ingin melihat data per gambar
        first_result = results[0]
        first_average_rgb = first_result['average_rgb']
        first_contrast = first_result['contrast']
        first_correlation = first_result['correlation']
        first_energy = first_result['energy']
        first_homogeneity = first_result['homogeneity']
        first_dissimilarity = first_result['dissimilarity']

        # Menampilkan hasil ke template
        return render_template('knn/knn_bersih.html', results=results)

    return render_template('knn/knn_bersih.html')

