import streamlit as st
import pandas as pd
import numpy as np

# Konfigurasi Halaman
st.set_page_config(
    page_title="Hybrid AI HAR - Kelompok A6",
    page_icon="🏃",
    layout="wide"
)

# Judul Utama
st.title("🏃 Intelligent Human Activity Recognition (HAR) System")
st.caption("Tugas Besar Kecerdasan Buatan (TE2514031) | Hybrid Intelligent System: GA + PSO + CNN-LSTM + Fuzzy Logic")

# Sidebar Navigasi (8 Menu Wajib Sesuai Panduan)
st.sidebar.header("Navigasi Sistem")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Project Overview",
        "2. Dataset Explorer (EDA)",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network (CNN-LSTM)",
        "6. Fuzzy Inference System",
        "7. Prediction / Simulation",
        "8. Model Comparison",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Status Progres:** Minggu 13 (EDA, Baseline CNN-LSTM & GA Feature Selection)\n\n"
    "**Kelompok A6 - Kelas A**\n"
    "Institut Teknologi Kalimantan"
)

# ==========================================
# DATA HASIL EKSPERIMEN GA (MINGGU 13)
# ==========================================
ga_runs_df = pd.DataFrame({
    "Run": [1, 2, 3, 4, 5],
    "Seed": [42, 123, 202, 303, 404],
    "Best Fitness": [0.96420, 0.96602, 0.96287, 0.96438, 0.96388],
    "Fitur Terpilih": [272, 244, 264, 270, 268],
    "Reduksi Fitur (%)": [
        round((561 - 272) / 561 * 100, 2),
        round((561 - 244) / 561 * 100, 2),
        round((561 - 264) / 561 * 100, 2),
        round((561 - 270) / 561 * 100, 2),
        round((561 - 268) / 561 * 100, 2),
    ],
})

ga_histories = {
    "Seed 123 (Terbaik - 244 Fitur)": {
        "Best Fitness": [0.95835, 0.96022, 0.96099, 0.96099, 0.96235, 0.96244, 0.96362, 0.96448, 0.96448, 0.96448, 0.96475, 0.96484, 0.96543, 0.96602, 0.96602],
        "Mean Fitness": [0.95199, 0.95464, 0.95827, 0.96041, 0.96089, 0.96109, 0.96173, 0.96207, 0.96256, 0.96288, 0.96320, 0.96342, 0.96391, 0.96426, 0.96409],
    },
    "Seed 42 (272 Fitur)": {
        "Best Fitness": [0.95723, 0.95814, 0.95926, 0.96116, 0.96116, 0.96116, 0.96180, 0.96180, 0.96325, 0.96325, 0.96325, 0.96402, 0.96411, 0.96420, 0.96420],
        "Mean Fitness": [0.95216, 0.95530, 0.95653, 0.95734, 0.95733, 0.95711, 0.95790, 0.95907, 0.95980, 0.96127, 0.96224, 0.96274, 0.96283, 0.96311, 0.96341],
    },
    "Seed 202 (264 Fitur)": {
        "Best Fitness": [0.95849, 0.95858, 0.96016, 0.96053, 0.96075, 0.96151, 0.96151, 0.96219, 0.96219, 0.96219, 0.96279, 0.96279, 0.96279, 0.96279, 0.96287],
        "Mean Fitness": [0.95418, 0.95586, 0.95789, 0.95859, 0.95907, 0.96023, 0.96057, 0.96051, 0.96123, 0.96149, 0.96167, 0.96190, 0.96211, 0.96191, 0.96238],
    },
    "Seed 303 (270 Fitur)": {
        "Best Fitness": [0.96125, 0.96125, 0.96130, 0.96264, 0.96264, 0.96293, 0.96320, 0.96320, 0.96370, 0.96370, 0.96370, 0.96370, 0.96379, 0.96429, 0.96438],
        "Mean Fitness": [0.95256, 0.95573, 0.95833, 0.96028, 0.96054, 0.96114, 0.96135, 0.96164, 0.96242, 0.96211, 0.96242, 0.96252, 0.96312, 0.96315, 0.96343],
    },
    "Seed 404 (268 Fitur)": {
        "Best Fitness": [0.95755, 0.95887, 0.95962, 0.95971, 0.96116, 0.96234, 0.96243, 0.96243, 0.96243, 0.96252, 0.96261, 0.96361, 0.96379, 0.96379, 0.96388],
        "Mean Fitness": [0.95078, 0.95521, 0.95716, 0.95784, 0.95847, 0.95907, 0.96036, 0.96073, 0.96168, 0.96185, 0.96150, 0.96230, 0.96221, 0.96243, 0.96297],
    },
}

# ==========================================
# HALAMAN 1: PROJECT OVERVIEW
# ==========================================
if menu == "1. Project Overview":
    st.header("Gambaran Umum Proyek & Arsitektur Sistem")
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.subheader("Latar Belakang Masalah")
        st.write(
            "Pengenalan aktivitas fisik manusia (*Human Activity Recognition*) berbasis sensor "
            "smartphone (*accelerometer* dan *gyroscope*) memiliki dimensi fitur yang sangat besar (561 fitur). "
            "Tanpa penyaringan fitur dan penyetelan arsitektur yang tepat, model prediksi rentan mengalami "
            "komputasi lambat dan *overfitting*."
        )
        st.subheader("Alur Kerja Sistem Hibrida (Pipeline)")
        st.markdown(
            """
            1. **Dataset UCI ID 240 & Preprocessing:** Normalisasi `StandardScaler` (*fit* hanya pada data latih untuk mencegah *data leakage*).
            2. **Genetic Algorithm (GA):** Menyeleksi subset fitur sensor paling informatif dari 561 fitur *(Selesai - Minggu 13)*.
            3. **Particle Swarm Optimization (PSO):** Mengoptimasi *hyperparameter* CNN-LSTM (*filter*, *kernel*, LSTM units, *dropout*, *learning rate*).
            4. **CNN-LSTM:** Ekstraksi pola spasial-temporal untuk klasifikasi 6 aktivitas fisik.
            5. **Fuzzy Inference System (FIS):** Mengolah probabilitas *softmax* menjadi tingkat keyakinan keputusan (*Activity Confidence*).
            """
        )

    with col2:
        st.subheader("Identitas Kelompok A6")
        anggota_df = pd.DataFrame({
            "NIM": ["04231033", "04231082", "04231052", "04231015"],
            "Nama Mahasiswa": [
                "Ferry Kurniawan",
                "Stepanus Pabarrung",
                "Muhammad Fadhilah Rahman",
                "Balin Priya Suhada",
            ],
            "Fokus Peran": [
                "Pipeline & Baseline CNN-LSTM",
                "Genetic Algorithm (Feature Selection)",
                "PSO Tuning & Evaluasi Model",
                "Fuzzy Logic & Streamlit Dashboard",
            ],
        })
        st.dataframe(anggota_df, use_container_width=True, hide_index=True)
        st.markdown(
            """
            * **Mata Kuliah:** Kecerdasan Buatan (TE2514031)
            * **Dosen Pengampu:** Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.
            * **Dataset:** UCI Machine Learning Repository (ID 240)
            """
        )

# ==========================================
# HALAMAN 2: DATASET EXPLORER (EDA)
# ==========================================
elif menu == "2. Dataset Explorer (EDA)":
    st.header("Exploratory Data Analysis (Dataset UCI HAR ID 240)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sampel", "10.299")
    c2.metric("Fitur Sensor Awal", "561")
    c3.metric("Jumlah Kelas", "6 Aktivitas")
    c4.metric("Missing Values", "0 (Bersih)")

    st.subheader("Distribusi Sampel per Kelas (Split Anti-Leakage)")
    dist_df = pd.DataFrame({
        "Aktivitas": [
            "WALKING",
            "WALKING_UPSTAIRS",
            "WALKING_DOWNSTAIRS",
            "SITTING",
            "STANDING",
            "LAYING",
        ],
        "Training (80%)": [981, 858, 789, 1029, 1099, 1125],
        "Validation (20%)": [245, 215, 197, 257, 275, 282],
        "Testing": [496, 471, 420, 491, 532, 537],
    })
    dist_df["Total"] = dist_df["Training (80%)"] + dist_df["Validation (20%)"] + dist_df["Testing"]

    col_tbl, col_chart = st.columns([1.1, 1])
    with col_tbl:
        st.dataframe(dist_df, use_container_width=True, hide_index=True)
    with col_chart:
        st.bar_chart(dist_df.set_index("Aktivitas")[["Training (80%)", "Validation (20%)", "Testing"]])

    st.success(
        "Dataset tergolong seimbang (*balanced*) pada rentang 13,65% – 18,88% per kelas. "
        "Normalisasi `StandardScaler` dilakukan hanya pada 5.881 data *Training* (mean ≈ 0, std ≈ 1) "
        "untuk mencegah *data leakage*."
    )

# ==========================================
# HALAMAN 3: GA OPTIMIZATION (MINGGU 13)
# ==========================================
elif menu == "3. GA Optimization":
    st.header("Genetic Algorithm (GA) — Feature Selection (Minggu 13)")
    st.write(
        "Seleksi fitur menggunakan kromosom biner berdimensi 561 gen untuk mencari subset fitur sensor paling "
        "informatif dengan fungsi objektif berbasis akurasi validasi dan penalti kompleksitas fitur ($\\alpha = 0.05$)."
    )

    # Ringkasan Metrik Utama
    best_fit = ga_runs_df["Best Fitness"].max()
    mean_fit = ga_runs_df["Best Fitness"].mean()
    std_fit = ga_runs_df["Best Fitness"].std()
    best_feat = int(ga_runs_df.loc[ga_runs_df["Best Fitness"].idxmax(), "Fitur Terpilih"])
    red_pct = round((561 - best_feat) / 561 * 100, 2)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Fitness Global", f"{best_fit:.5f}", "Seed 123")
    m2.metric("Mean ± Std (5 Runs)", f"{mean_fit:.5f}", f"± {std_fit:.5f}")
    m3.metric("Fitur Terbaik Terpilih", f"{best_feat} / 561", f"-{561 - best_feat} fitur")
    m4.metric("Reduksi Dimensi", f"{red_pct}%", "Lebih efisien")

    st.markdown("---")

    col_param, col_runs = st.columns([1, 1.4])
    with col_param:
        st.subheader("Parameter GA")
        param_df = pd.DataFrame({
            "Parameter": [
                "Jumlah Fitur (Gen)",
                "Ukuran Populasi",
                "Jumlah Generasi",
                "Crossover Rate (pc)",
                "Mutation Rate (pm)",
                "Elitism",
                "Penalti Fitur (Alpha)",
                "Independent Runs",
            ],
            "Nilai": [
                "561 (Biner 0/1)",
                "20 individu",
                "15 generasi",
                "0.80",
                "0.00178 (≈ 1/561)",
                "2 individu terbaik",
                "0.05",
                "5 Runs (Seed 42, 123, 202, 303, 404)",
            ],
        })
        st.dataframe(param_df, use_container_width=True, hide_index=True)

    with col_runs:
        st.subheader("Rekapitulasi 5 Independent Runs")
        st.dataframe(ga_runs_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Rata-rata fitur terpilih: **{ga_runs_df['Fitur Terpilih'].mean():.1f} fitur** "
            f"(rata-rata reduksi **{ga_runs_df['Reduksi Fitur (%)'].mean():.2f}%**)."
        )

    st.markdown("---")
    st.subheader("Kurva Konvergensi GA per Generasi")
    selected_seed = st.selectbox("Pilih Run / Seed untuk melihat grafik konvergensi:", list(ga_histories.keys()))

    hist_df = pd.DataFrame(ga_histories[selected_seed])
    hist_df.index = range(1, 16)
    hist_df.index.name = "Generasi"

    st.line_chart(hist_df)

    st.info(
        "**Analisis Konvergensi:** Pada seluruh 5 *seed* pengujian, nilai *Best Fitness* dan *Mean Fitness* "
        "meningkat secara konsisten dari Generasi 1 hingga Generasi 15 dengan standar deviasi antar-run yang "
        "sangat kecil (±0,00114). Hal ini membuktikan GA stabil dalam memangkas lebih dari separuh fitur sensor "
        "yang redundan tanpa mengorbankan akurasi klasifikasi."
    )

# ==========================================
# HALAMAN 4: PSO OPTIMIZATION
# ==========================================
elif menu == "4. PSO Optimization":
    st.header("Particle Swarm Optimization (PSO) — Hyperparameter Tuning")
    st.warning("🚧 Tahap ini dijadwalkan pada **Minggu 14**: Optimasi jumlah filter Conv1D, kernel size, unit LSTM, dropout, dan learning rate.")

# ==========================================
# HALAMAN 5: NEURAL NETWORK (CNN-LSTM)
# ==========================================
elif menu == "5. Neural Network (CNN-LSTM)":
    st.header("Evaluasi Model Baseline CNN-LSTM (Minggu 12)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Test Accuracy (Baseline)", "81.51%")
    c2.metric("Macro Avg F1-Score", "0.81")
    c3.metric("Jumlah Fitur Input", "561 (Tanpa Seleksi)")

    st.subheader("Arsitektur Baseline CNN-LSTM")
    st.code(
        "Input (561, 1) -> Conv1D(32, kernel=3, relu) -> MaxPooling1D(2) "
        "-> LSTM(64) -> Dropout(0.3) -> Dense(6, softmax)\n"
        "Optimizer: Adam | Epochs: 10 | Batch Size: 64",
        language="text",
    )
    st.info(
        "Model *baseline* mengenali aktivitas statis `LAYING` dengan sangat baik (F1-Score 1.00), "
        "namun masih tumpang tindih pada gerakan dinamis (`WALKING` 0.70 & `WALKING_UPSTAIRS` 0.75). "
        "Subset 244 fitur hasil GA (Minggu 13) akan digunakan untuk menyempurnakan pelatihan model selanjutnya."
    )

# ==========================================
# HALAMAN 6: FUZZY INFERENCE SYSTEM
# ==========================================
elif menu == "6. Fuzzy Inference System":
    st.header("Fuzzy Inference System (FIS) — Activity Confidence")
    st.warning("🚧 Tahap ini dijadwalkan pada **Minggu 15**: Pemetaan probabilitas *softmax* menjadi kategori keyakinan (Low, Medium, High Confidence).")

# ==========================================
# HALAMAN 7: PREDICTION / SIMULATION
# ==========================================
elif menu == "7. Prediction / Simulation":
    st.header("Simulasi Prediksi Aktivitas Fisik")
    st.warning("🚧 Fitur simulasi interaktif akan diaktifkan pada **Minggu 15** setelah model final (GA + PSO + CNN-LSTM + Fuzzy) disimpan.")

# ==========================================
# HALAMAN 8: MODEL COMPARISON
# ==========================================
elif menu == "8. Model Comparison":
    st.header("Perbandingan Performa 5 Model (Ablation Study)")

    comp_df = pd.DataFrame({
        "Model": [
            "Model A: Baseline CNN-LSTM",
            "Model B: GA + CNN-LSTM",
            "Model C: PSO + CNN-LSTM",
            "Model D: GA + PSO + CNN-LSTM",
            "Model E: GA + PSO + CNN-LSTM + Fuzzy",
        ],
        "Jumlah Fitur": ["561", "244 (Reduksi 56,51%)", "561", "244", "244"],
        "Status Progres": [
            "Selesai (Minggu 12)",
            "Seleksi GA Selesai (Minggu 13)",
            "Target Minggu 14",
            "Target Minggu 14",
            "Target Minggu 15",
        ],
        "Metrik / Akurasi": [
            "Test Acc: 81.51% (F1: 0.81)",
            "GA Best Fitness: 0.96602 (Seed 123)",
            "Menunggu Eksperimen PSO",
            "Menunggu Eksperimen Hibrida",
            "Menunggu Integrasi Fuzzy",
        ],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
