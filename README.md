# Tugas Besar Kecerdasan Buatan (TE2514031) — Kelompok A6

**Topik:** Intelligent Human Activity Recognition (HAR) from Smartphone Sensors  
**Dataset:** UCI Machine Learning Repository — Human Activity Recognition Using Smartphones (ID 240)  
**Arsitektur Hybrid:** Genetic Algorithm (GA) → Particle Swarm Optimization (PSO) → CNN-LSTM → Mamdani Fuzzy Inference System → Streamlit  
**Live Dashboard:** https://fziro-tubes-kb-2026-kelasa-kelompoka6-app-20ei7j.streamlit.app  

## Anggota Kelompok A6 (Kelas A — ITK)
| NIM | Nama Mahasiswa | Fokus Peran |
| :--- | :--- | :--- |
| 04231033 | Ferry Kurniawan | Pipeline, EDA, Preprocessing & Baseline CNN-LSTM |
| 04231082 | Stepanus Pabarrung | Genetic Algorithm (Feature Selection) |
| 04231052 | Muhammad Fadhilah Rahman | Particle Swarm Optimization & Evaluasi Model |
| 04231015 | Balin Priya Suhada | Fuzzy Inference System & Streamlit Dashboard |

## Hasil Eksperimen Pembanding (5 Model)
| Model | Fitur | Test Accuracy | Macro F1-Score | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| **Model A:** Baseline CNN-LSTM | 561 | 81.51% | 0.8100 | Patokan awal |
| **Model B:** GA + CNN-LSTM | 244 (-56.51%) | **86.77%** | **0.8646** | Akurasi tertinggi |
| **Model C:** PSO + CNN-LSTM | 561 | 85.34% | 0.8473 | Tuning 5 hyperparameter |
| **Model D:** GA + PSO + CNN-LSTM | 244 (-56.51%) | 85.04% | 0.8515 | Hibrida ringkas |
| **Model E:** GA + PSO + CNN-LSTM + Fuzzy | 244 (-56.51%) | 85.04% | 0.8515 | High Conf Acc: **89.94%** (ROC-AUC: **0.7025**) |
