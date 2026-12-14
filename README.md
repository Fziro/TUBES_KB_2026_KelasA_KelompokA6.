# Tugas Besar Kecerdasan Buatan (TE2514031) — Kelompok A6

**Topik:** Intelligent Human Activity Recognition (HAR) from Smartphone Sensors  
**Dataset:** UCI Machine Learning Repository — Human Activity Recognition Using Smartphones (ID 240)  
**Arsitektur Hybrid:** Genetic Algorithm (GA) → Particle Swarm Optimization (PSO) → 2-Blok CNN-LSTM → Mamdani Fuzzy Inference System → Streamlit  
**Live Dashboard:** https://fziro-tubes-kb-2026-kelasa-kelompoka6-app-20ei7j.streamlit.app  

## Anggota Kelompok A6 (Kelas A — ITK)
| NIM | Nama Mahasiswa | Kontribusi & Fokus Peran |
| :--- | :--- | :--- |
| 04231033 | **Ferry Kurniawan** | Koordinator Pipeline, EDA & Baseline (Model A), Integrasi & Revisi Model D–E, Manajemen GitHub/Artefak, serta Pengembangan & Deployment Streamlit |
| 04231082 | Stepanus Pabarrung | Implementasi Genetic Algorithm (Model B) dan Eksperimen Awal PSO (Model C) |
| 04231052 | Muhammad Fadhilah Rahman | Pemaparan Presentasi Bagian PSO dan Arsitektur CNN-LSTM |
| 04231015 | Balin Priya Suhada | Perancangan Draf Awal Fuzzy Inference System (Model E Tahap Awal) |

## Hasil Eksperimen Pembanding (5 Model)
| Model | Fitur | Test Accuracy | Macro F1-Score | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| **Model A:** Baseline CNN-LSTM | 561 | 81.51% | 0.8100 | Patokan awal tanpa optimasi |
| **Model B:** GA + CNN-LSTM | 244 (-56.51%) | 86.77% | 0.8646 | Reduksi fitur GA (+5.26% vs Baseline) |
| **Model C:** PSO + CNN-LSTM | 561 | 85.34% | 0.8473 | Tuning 5 hyperparameter (+3.83%) |
| **Model D (Revisi):** GA + PSO + 2-Blok CNN-LSTM | 272 (-51.52%) | **88.80%** | **0.8869** | Akurasi mentah tertinggi (+7.29% vs Baseline) |
| **Model E (Final):** Model D Revisi + Mamdani Fuzzy | 272 (-51.52%) | **88.80%** | **0.8869** | High Conf Acc: **92.55%** (ROC-AUC: **0.6911**) |

> **Catatan Transparansi Fitur (244 vs 272):** Model B menggunakan subset terbaik GA Run 2 (`Seed 123` — 244 fitur). Pada integrasi akhir Model D & E Revisi, sistem menggunakan artefak GA tersimpan dari Run 1 (`Seed 42` — 272 fitur, reduksi 51,52%) yang terverifikasi di `artifacts/ga_selected_features.npy` demi menjaga sinkronisasi penuh antar-artefak model, *scaler*, dan hasil evaluasi tanpa mengulang proses stokastik GA.
