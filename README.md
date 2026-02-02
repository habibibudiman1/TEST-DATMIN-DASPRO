# TEST-DATMIN-DASPRO

Test masuk asisten praktikum Data Mining 2026

## Deskripsi Proyek

Proyek ini merupakan aplikasi Data Mining untuk menganalisis kepuasan pengguna e-learning. Proyek ini dibangun sebagai bagian dari proses seleksi asisten praktikum Data Mining tahun 2026.

## Fitur Utama

- **Analisis Dataset**: Menggunakan dataset kepuasan pengguna e-learning
- **Model Machine Learning**: Terdapat tiga model yang telah dilatih:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
- **Preprocessing**: Dilengkapi dengan scaler untuk normalisasi data
- **Aplikasi Web**: Menggunakan Flask (app.py) untuk deployment

## Struktur File

| File                                      | Deskripsi                            |
| ----------------------------------------- | ------------------------------------ |
| `app.py`                                  | Aplikasi web Flask                   |
| `technical_test_datmin.py`                | Skrip Python utama untuk analisis    |
| `Technical_Test_Datmin.ipynb`             | Notebook Jupyter untuk eksperimen    |
| `dataset_kepuasan_pengguna_elearning.csv` | Dataset kepuasan pengguna e-learning |
| `logistic_regression_model.joblib`        | Model Logistic Regression terlatih   |
| `random_forest_model.joblib`              | Model Random Forest terlatih         |
| `svm_model.joblib`                        | Model SVM terlatih                   |
| `scaler.joblib`                           | Scaler untuk preprocessing data      |
| `requirements.txt`                        | Dependencies Python                  |

## Cara Menjalankan

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Jalankan aplikasi:

```bash
streamlit run app.py
```

atau Buka Link ini
https://seleksiasistenpraktikumdatmin.streamlit.app/

## Requirements

Lihat `requirements.txt` untuk daftar dependencies lengkap.

## Author

Kandidat Asisten Praktikum Data Mining 2026
