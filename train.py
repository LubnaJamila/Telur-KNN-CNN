import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import pickle

# Contoh data dan pelatihan model ketebalan
df_ketebalan = pd.read_excel('model/data_telur_ketebalan_200.xlsx')
X_ketebalan = df_ketebalan[['Nilai_R', 'Nilai_G', 'Nilai_B']]
y_ketebalan = df_ketebalan['Label']

X_train, X_test, y_train, y_test = train_test_split(X_ketebalan, y_ketebalan, test_size=0.2, random_state=42)
model_ketebalan = KNeighborsClassifier(n_neighbors=1)
model_ketebalan.fit(X_train, y_train)

with open('model/model_ketebalan.pkl', 'wb') as f:
    pickle.dump(model_ketebalan, f)

# Contoh data dan pelatihan model noda
df_noda_glcm = pd.read_excel('model/glcm_features_200.xlsx')  # File dataset GLCM
X_noda_glcm = df_noda_glcm[['Contrast', 'Correlation', 'Energy', 'Homogeneity']]  # Fitur GLCM
y_noda_glcm = df_noda_glcm['Label']  # Label Grade

# Split dataset menjadi train dan test
X_train, X_test, y_train, y_test = train_test_split(X_noda_glcm, y_noda_glcm, test_size=0.2, random_state=42)

# Inisialisasi model KNN untuk noda
model_noda_glcm = KNeighborsClassifier(n_neighbors=1)

# Latih model
model_noda_glcm.fit(X_train, y_train)

# Simpan model ke file
with open('model/model_noda_glcm.pkl', 'wb') as f:
    pickle.dump(model_noda_glcm, f)

print("Model dilatih dan disimpan.")
