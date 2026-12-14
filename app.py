import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Hybrid AI HAR - Kelompok A6",
    page_icon="🏃",
    layout="wide",
)

UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

# ==============================================================================
# MESIN MAMDANI FUZZY INFERENCE SYSTEM (PURE NUMPY — CEPAT & ANTI-ERROR)
# ==============================================================================
def trapmf(x, a, b, c, d):
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    else:
        y[x == a] = 1.0
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        idx = (x > c) & (x <= d)
        y[idx] = (d - x[idx]) / (d - c)
    else:
        y[x == d] = 1.0
    return np.clip(y, 0.0, 1.0)


def trimf(x, a, b, c):
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    if c > b:
        idx = (x > b) & (x <= c)
        y[idx] = (c - x[idx]) / (c - b)
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def compute_mamdani_fis(probs):
    probs = np.asarray(probs, dtype=float)
    s = np.sort(probs)
    p_max = float(np.clip(s[-1], 1 / 6, 1.0))
    p_second = float(s[-2])
    margin_val = float(np.clip(p_max - p_second, 0.0, 1.0))

    # Fuzzifikasi Input 1: Maximum Probability
    pm_arr = np.array([p_max])
    pm_low = float(trapmf(pm_arr, 1 / 6, 1 / 6, 0.30, 0.50)[0])
    pm_med = float(trimf(pm_arr, 0.30, 0.55, 0.80)[0])
    pm_high = float(trapmf(pm_arr, 0.65, 0.82, 1.00, 1.00)[0])

    # Fuzzifikasi Input 2: Probability Margin
    mg_arr = np.array([margin_val])
    mg_low = float(trapmf(mg_arr, 0.00, 0.00, 0.10, 0.25)[0])
    mg_med = float(trimf(mg_arr, 0.10, 0.35, 0.60)[0])
    mg_high = float(trapmf(mg_arr, 0.30, 0.55, 1.00, 1.00)[0])

    # 8 Aturan Mamdani (AND = min)
    r1 = min(pm_low, mg_low)    # -> Low
    r2 = min(pm_low, mg_med)    # -> Low
    r3 = min(pm_low, mg_high)   # -> Moderate
    r4 = min(pm_med, mg_low)    # -> Low
    r5 = min(pm_med, mg_med)    # -> Moderate
    r6 = min(pm_med, mg_high)   # -> High
    r7 = min(pm_high, mg_med)   # -> High
    r8 = min(pm_high, mg_high)  # -> High

    # Agregasi Konsekuen (OR = max)
    alpha_low = max(r1, r2, r4)
    alpha_mod = max(r3, r5)
    alpha_high = max(r6, r7, r8)

    # Defuzzifikasi Centroid
    u = np.linspace(0.0, 1.0, 1001)
    mf_low = trapmf(u, 0.0, 0.0, 0.2, 0.4)
    mf_mod = trimf(u, 0.2, 0.5, 0.8)
    mf_high = trapmf(u, 0.6, 0.8, 1.0, 1.0)

    agg = np.maximum.reduce([
        np.minimum(alpha_low, mf_low),
        np.minimum(alpha_mod, mf_mod),
        np.minimum(alpha_high, mf_high),
    ])

    denom = np.sum(agg)
    score = float(np.sum(agg * u) / denom) if denom > 1e-9 else 0.5

    # Penentuan Kategori Output
    sc_arr = np.array([score])
    deg = {
        "Low Confidence": float(trapmf(sc_arr, 0.0, 0.0, 0.2, 0.4)[0]),
        "Moderate Confidence": float(trimf(sc_arr, 0.2, 0.5, 0.8)[0]),
        "High Confidence": float(trapmf(sc_arr, 0.6, 0.8, 1.0, 1.0)[0]),
    }
    category = max(deg, key=deg.get)

    return {
        "p_max": p_max,
        "p_second": p_second,
        "margin": margin_val,
        "score": score,
        "category": category,
        "degrees": deg,
        "rules": [r1, r2, r3, r4, r5, r6, r7, r8],
    }


@st.cache_data
def load_model_d_csv():
    for path in [
        "artifacts/model_d_test_probabilities.csv",
        "model_d_test_probabilities.csv",
    ]:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


# ==============================================================================
# DATA EKSPERIMEN GA (MINGGU 13)
# ==============================================================================
ga_runs_df = pd.DataFrame({
    "Run": [1, 2, 3, 4, 5],
    "Seed": [42, 123, 202, 303, 404],
    "Best Fitness": [0.96420, 0.96602, 0.96287, 0.96438, 0.96388],
    "Fitur Terpilih": [272, 244, 264, 270, 268],
    "Reduksi Fitur (%)": [51.52, 56.51, 52.94, 51.87, 52.23],
})

ga_histories = {
    "Seed 123 (Terbaik W13 - 244 Fitur)": {
        "Best Fitness": [0.95835, 0.96022, 0.96099, 0.96099, 0.96235, 0.96244, 0.96362, 0.96448, 0.96448, 0.96448, 0.96475, 0.96484, 0.96543, 0.96602, 0.96602],
        "Mean Fitness": [0.95199, 0.95464, 0.95827, 0.96041, 0.96089, 0.96109, 0.96173, 0.96207, 0.96256, 0.96288, 0.96320, 0.96342, 0.96391, 0.96426, 0.96409],
    },
    "Seed 42 (Artefak Tersimpan - 272 Fitur | Model D & E Revisi)": {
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

# ==============================================================================
# HEADER & SIDEBAR NAVIGASI
# ==============================================================================
st.title("🏃 Intelligent Human Activity Recognition (HAR) System")
st.caption(
    "Tugas Besar Kecerdasan Buatan (TE2514031) | Hybrid Intelligent System: "
    "GA + PSO + 2-Blok CNN-LSTM + Mamdani Fuzzy Logic (Revisi Final)"
)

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
st.sidebar.success(
    "**Status Proyek:** FINAL REVISI (100% Terintegrasi)\n\n"
    "**Model D & E Acc:** 88.80%\n"
    "**High Conf Acc:** 92.55%\n"
    "**Kelompok A6 — Kelas A**\n"
    "Institut Teknologi Kalimantan"
)
st.sidebar.markdown(f"🔗 [Sumber Dataset UCI (ID 240)]({UCI_PAGE_URL})")

# ==============================================================================
# HALAMAN 1: PROJECT OVERVIEW
# ==============================================================================
if menu == "1. Project Overview":
    st.header("1. Gambaran Umum Proyek & Arsitektur Sistem")
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.subheader("Latar Belakang Masalah")
        st.write(
            "Pengenalan aktivitas fisik manusia (*Human Activity Recognition*) berbasis sensor "
            "smartphone (*accelerometer* dan *gyroscope*) memiliki dimensi fitur yang sangat besar (561 fitur). "
            "Tanpa penyaringan fitur dan optimasi arsitektur yang tepat, model prediksi rentan mengalami "
            "komputasi lambat, *overfitting*, dan ketidakpastian pada aktivitas transisi."
        )
        st.subheader("Alur Kerja Sistem Hibrida (End-to-End Pipeline)")
        st.markdown(
            """
1. **Dataset UCI ID 240 & Preprocessing:** Normalisasi `StandardScaler` (*fit* hanya pada data latih untuk mencegah *data leakage*).
2. **Genetic Algorithm (GA):** Menyeleksi fitur sensor paling informatif dari 561 fitur (reduksi **56,51%** menjadi **244 fitur** pada Model B dan **51,52%** menjadi **272 fitur** pada Model D & E Revisi).
3. **Particle Swarm Optimization (PSO):** Mengoptimasi 5 *hyperparameter* CNN-LSTM secara langsung pada ruang fitur hasil seleksi GA (*filter, kernel, LSTM units, dropout, learning rate*).
4. **2-Blok CNN-LSTM:** Ekstraksi pola spasial-temporal mendalam dengan penjadwalan *learning rate* adaptif (`ReduceLROnPlateau`) hingga mencapai akurasi uji **88,80%**.
5. **Mamdani Fuzzy Inference System (FIS):** Mengolah probabilitas *softmax* (`P_max` & `Margin`) menjadi tingkat keyakinan keputusan (*Low, Moderate, High Confidence*) dengan ketepatan *High Confidence* **92,55%**.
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
            "Kontribusi & Fokus Peran": [
                "Koordinator Pipeline, EDA & Model A, Integrasi & Revisi Model D–E, Manajemen GitHub, & Deployment Streamlit",
                "Implementasi Genetic Algorithm (Model B) & Eksperimen Awal PSO (Model C)",
                "Pemaparan Presentasi Bagian PSO & Arsitektur CNN-LSTM",
                "Perancangan Draf Awal Fuzzy Inference System (Model E Tahap Awal)",
            ],
        })
        st.dataframe(anggota_df, use_container_width=True, hide_index=True)
        st.markdown(
            f"""
- **Mata Kuliah:** Kecerdasan Buatan (TE2514031)
- **Dosen Pengampu:** Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.
- **Sumber Dataset Resmi:** [UCI Machine Learning Repository (ID 240)]({UCI_PAGE_URL})
            """
        )

# ==============================================================================
# HALAMAN 2: DATASET EXPLORER (EDA)
# ==============================================================================
elif menu == "2. Dataset Explorer (EDA)":
    st.header("2. Exploratory Data Analysis (Dataset UCI HAR ID 240)")
    st.markdown(
        f"**Sumber Resmi:** [Human Activity Recognition Using Smartphones — UCI ID 240]({UCI_PAGE_URL}) "
        f"| [Unduh Arsip Dataset (.zip)]({UCI_ZIP_URL})"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sampel", "10.299")
    c2.metric("Fitur Sensor Awal", "561")
    c3.metric("Jumlah Kelas", "6 Aktivitas")
    c4.metric("Missing Values", "0 (Bersih)")

    st.subheader("Distribusi Sampel per Kelas (Split Anti-Leakage)")
    dist_df = pd.DataFrame({
        "Kode UCI": [1, 2, 3, 4, 5, 6],
        "Aktivitas": ACTIVITY_NAMES,
        "Training (80%)": [981, 858, 789, 1029, 1099, 1125],
        "Validation (20%)": [245, 215, 197, 257, 275, 282],
        "Testing": [496, 471, 420, 491, 532, 537],
    })
    dist_df["Total"] = dist_df["Training (80%)"] + dist_df["Validation (20%)"] + dist_df["Testing"]
    dist_df["Persentase (%)"] = (dist_df["Total"] / dist_df["Total"].sum() * 100).round(2)

    col_tbl, col_chart = st.columns([1.2, 1])
    with col_tbl:
        st.dataframe(dist_df, use_container_width=True, hide_index=True)
    with col_chart:
        st.bar_chart(dist_df.set_index("Aktivitas")[["Training (80%)", "Validation (20%)", "Testing"]])

    st.success(
        "Dataset tersebar seimbang (*balanced*) pada rentang 13,65% – 18,88% per kelas dengan 0 *missing values*. "
        "Normalisasi `StandardScaler` dilakukan hanya pada 5.881 data *Training* untuk menjamin tidak ada *data leakage*."
    )

# ==============================================================================
# HALAMAN 3: GA OPTIMIZATION
# ==============================================================================
elif menu == "3. GA Optimization":
    st.header("3. Genetic Algorithm (GA) — Feature Selection")
    st.write(
        "Seleksi fitur memakai kromosom biner 561 gen untuk mencari subset sensor paling informatif "
        "dengan fungsi objektif berbasis akurasi validasi dan penalti jumlah fitur ($\\alpha = 0.05$)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Fitness Global", "0.96602", "Seed 123 (244 fitur)")
    m2.metric("Mean ± Std (5 Runs)", "0.96427", "± 0.00114")
    m3.metric("Subset Model B / D Revisi", "244 / 272", "dari 561 fitur")
    m4.metric("Reduksi Dimensi", "51.52% – 56.51%", "Bebas noise")

    st.markdown("---")
    col_param, col_runs = st.columns([1, 1.35])
    with col_param:
        st.subheader("Parameter GA")
        param_df = pd.DataFrame({
            "Parameter": [
                "Representasi Kromosom",
                "Ukuran Populasi",
                "Jumlah Generasi",
                "Crossover Rate (pc)",
                "Mutation Rate (pm)",
                "Elitism",
                "Penalti Fitur (Alpha)",
                "Independent Runs",
            ],
            "Nilai": [
                "561 Gen Biner (0/1)",
                "20 individu",
                "15 generasi",
                "0.80 (One-Point)",
                "0.00178 (1/561)",
                "2 individu terbaik",
                "0.05",
                "5 Runs (Seed 42, 123, 202, 303, 404)",
            ],
        })
        st.dataframe(param_df, use_container_width=True, hide_index=True)

    with col_runs:
        st.subheader("Rekapitulasi 5 Independent Runs")
        st.dataframe(ga_runs_df, use_container_width=True, hide_index=True)
        st.caption("Rata-rata fitur terpilih: **263,6 fitur** (± 11,35), rata-rata reduksi **53,01%**.")

    st.info(
        "📌 **Catatan Reproduksibilitas Artefak GA (244 vs 272 Fitur):** Pada eksperimen Minggu 13, **Run 2 (Seed 123 — 244 fitur)** "
        "digunakan untuk evaluasi **Model B (86,77%)**. Namun, berkas artefak indeks fitur yang tersimpan permanen di repositori "
        "(`artifacts/ga_selected_features.npy`) berasal dari **Run 1 (Seed 42 — 272 fitur, reduksi 51,52%)**. Karena menjalankan ulang GA "
        "di *runtime* Colab berbeda menghasilkan sedikit pergeseran subset fitur akibat perbedaan presisi *solver*, integrasi akhir **Model D & E Revisi** "
        "secara konsisten menggunakan artefak tersimpan **Run 1 (272 fitur)** agar seluruh artefak model, *scaler*, dan hasil evaluasi tetap 100% sinkron dan dapat direproduksi."
    )

    st.markdown("---")
    st.subheader("Kurva Konvergensi GA per Generasi")
    selected_seed = st.selectbox("Pilih Run / Seed:", list(ga_histories.keys()))
    hist_df = pd.DataFrame(ga_histories[selected_seed])
    hist_df.index = range(1, 16)
    hist_df.index.name = "Generasi"
    st.line_chart(hist_df)

# ==============================================================================
# HALAMAN 4: PSO OPTIMIZATION
# ==============================================================================
elif menu == "4. PSO Optimization":
    st.header("4. Particle Swarm Optimization (PSO) — Hyperparameter Tuning")
    st.write(
        "PSO mencari kombinasi optimal 5 *hyperparameter* CNN-LSTM secara otomatis dengan meminimalkan "
        "nilai *fitness* $= 1 - \\text{Validation Accuracy}$. Pada revisi final, PSO dijalankan langsung "
        "di ruang fitur terpilih GA (272 fitur) dengan evaluasi lebih matang (**6 partikel, 4 iterasi, 6 epoch/partikel**)."
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Best Fitness PSO (Revisi)", "0.08022", "vs 0.13120 (Model C)")
    p2.metric("Best Val Acc (Search)", "91.98%", "6 Epoch/Partikel")
    p3.metric("Test Acc Model D Revisi", "88.80%", "+7.29% vs Baseline")
    p4.metric("Macro F1 Model D Revisi", "0.8869", "272 Fitur GA")

    st.markdown("---")
    col_cfg, col_hp = st.columns([1, 1.35])
    with col_cfg:
        st.subheader("Konfigurasi Swarm PSO")
        pso_cfg_df = pd.DataFrame({
            "Parameter PSO": [
                "Jumlah Partikel",
                "Jumlah Iterasi",
                "Epoch per Evaluasi",
                "Dimensi Pencarian",
                "Inertia Weight (w)",
                "Cognitive Weight (c1)",
                "Social Weight (c2)",
                "Fungsi Fitness",
            ],
            "Model C (561 Fitur)": [
                "5 partikel",
                "3 iterasi",
                "3 epoch",
                "5 hyperparameter",
                "0.7",
                "1.5",
                "1.5",
                "1 - Val Accuracy",
            ],
            "Model D Revisi (272 Fitur)": [
                "6 partikel",
                "4 iterasi",
                "6 epoch",
                "5 hyperparameter",
                "0.7",
                "1.5",
                "1.5",
                "1 - Val Accuracy",
            ],
        })
        st.dataframe(pso_cfg_df, use_container_width=True, hide_index=True)

    with col_hp:
        st.subheader("Hyperparameter Terbaik Hasil PSO")
        hp_df = pd.DataFrame({
            "Hyperparameter": [
                "Conv1D Filters",
                "Kernel Size",
                "LSTM Units",
                "Dropout Rate",
                "Learning Rate (Adam)",
            ],
            "Baseline (Model A)": ["32", "3", "64", "0.300", "0.001000"],
            "PSO Model C (561 Fitur)": ["48", "6", "96", "0.265", "0.003410"],
            "PSO Model D Revisi (272 Fitur)": ["96", "3", "128", "0.450", "0.002346"],
        })
        st.dataframe(hp_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Kurva Konvergensi Global Best Fitness PSO (Model D Revisi — 272 Fitur)")
    pso_conv_df = pd.DataFrame(
        {"Global Best Fitness (1 - Val Acc)": [0.09721, 0.08362, 0.08362, 0.08022]},
        index=[1, 2, 3, 4],
    )
    pso_conv_df.index.name = "Iterasi"
    st.line_chart(pso_conv_df)
    st.info(
        "Pencarian PSO langsung pada 272 fitur GA menunjukkan konvergensi bertahap yang sehat: "
        "Best Fitness turun dari **0,09721** (Iterasi 1, Val Acc 90,28%) menjadi **0,08362** (Iterasi 2–3, Val Acc 91,64%) "
        "dan mencapai **0,08022** pada Iterasi 4 (Val Acc **91,98%**)."
    )

# ==============================================================================
# HALAMAN 5: NEURAL NETWORK (CNN-LSTM)
# ==============================================================================
elif menu == "5. Neural Network (CNN-LSTM)":
    st.header("5. Arsitektur & Evaluasi Model CNN-LSTM")

    tab_d, tab_bc, tab_a = st.tabs([
        "Model D Revisi V2 (GA + PSO + 2-Blok CNN-LSTM)",
        "Model B (GA) & Model C (PSO)",
        "Model A (Baseline)",
    ])

    with tab_d:
        st.subheader("Model D Revisi V2 — Hybrid GA (272 Fitur) + PSO + 2-Blok CNN-LSTM")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", "88.80%", "+7.29% vs Baseline | +2.03% vs Model B")
        c2.metric("Macro Precision", "0.8877")
        c3.metric("Macro Recall", "0.8868")
        c4.metric("Macro F1-Score", "0.8869")

        st.code(
            "Input (272, 1) -> Conv1D(96, k=3, relu, same) -> MaxPooling1D(2)\n"
            "-> Conv1D(96, k=3, relu, same) -> MaxPooling1D(2) -> LSTM(128)\n"
            "-> Dropout(0.45) -> Dense(64, relu) -> Dense(6, softmax)\n"
            "Optimizer: Adam(lr=0.002346) | ReduceLROnPlateau + EarlyStopping (Best Epoch: 25) | Total Params: 151,974",
            language="text",
        )

        df_d = load_model_d_csv()
        if df_d is not None:
            st.subheader("Confusion Matrix Model D Revisi V2 (2.947 Data Uji)")
            y_t = df_d["actual_label"].to_numpy(dtype=int)
            y_p = df_d["predicted_label"].to_numpy(dtype=int)
            cm = np.zeros((6, 6), dtype=int)
            for t_val, p_val in zip(y_t, y_p):
                cm[t_val, p_val] += 1

            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(6))
            ax.set_yticks(range(6))
            ax.set_xticklabels(ACTIVITY_NAMES, rotation=35, ha="right", fontsize=8)
            ax.set_yticklabels(ACTIVITY_NAMES, fontsize=8)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            ax.set_title("Confusion Matrix — Model D Revisi V2 (88.80%)")
            thresh = cm.max() / 2.0
            for i in range(6):
                for j in range(6):
                    ax.text(
                        j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=9,
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Unggah `artifacts/model_d_test_probabilities.csv` ke GitHub untuk menampilkan Confusion Matrix otomatis.")

    with tab_bc:
        col_b, col_c = st.columns(2)
        with col_b:
            st.subheader("Model B (GA + CNN-LSTM)")
            st.metric("Test Accuracy", "86.77%", "+5.26% vs Baseline")
            st.write("- **Input:** 244 fitur terpilih GA (Seed 123)")
            st.write("- **Arsitektur:** Conv1D(32, k=3) → MaxPool(2) → LSTM(64) → Dropout(0.3)")
            st.write("- **Precision / Recall / F1:** 0.8658 / 0.8642 / 0.8646")
        with col_c:
            st.subheader("Model C (PSO + CNN-LSTM)")
            st.metric("Test Accuracy", "85.34%", "+3.83% vs Baseline")
            st.write("- **Input:** 561 fitur utuh")
            st.write("- **Arsitektur:** Conv1D(48, k=6) → MaxPool(2) → LSTM(96) → Dropout(0.265)")
            st.write("- **Precision / Recall / F1:** 0.8582 / 0.8462 / 0.8473")

    with tab_a:
        st.subheader("Model A — Baseline CNN-LSTM (Minggu 12)")
        st.metric("Test Accuracy", "81.51%", "561 Fitur, 10 Epoch")
        st.code(
            "Input (561, 1) -> Conv1D(32, kernel=3, relu) -> MaxPooling1D(2) "
            "-> LSTM(64) -> Dropout(0.3) -> Dense(6, softmax)",
            language="text",
        )

# ==============================================================================
# HALAMAN 6: FUZZY INFERENCE SYSTEM (MODEL E)
# ==============================================================================
elif menu == "6. Fuzzy Inference System":
    st.header("6. Mamdani Fuzzy Inference System (Model E Revisi — Activity Confidence)")
    st.write(
        "Lapisan *Fuzzy Logic* mengolah distribusi probabilitas *softmax* dari **Model D Revisi V2** menjadi indeks keyakinan "
        "keputusan (*Activity Confidence*) agar sistem dapat membedakan prediksi yang pasti vs aktivitas transisi/ragu."
    )

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("FIS ROC-AUC Score", "0.6911", "Benar vs Salah")
    f2.metric("Mean Confidence (Benar)", "0.8115", "2.617 sampel")
    f3.metric("Mean Confidence (Salah)", "0.6311", "330 sampel")
    f4.metric("Akurasi High Confidence", "92.55%", "2.446 / 2.643 benar")

    st.markdown("---")
    st.subheader("Fungsi Keanggotaan (Membership Functions)")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))

    u_pm = np.linspace(1 / 6, 1.0, 500)
    axes[0].plot(u_pm, trapmf(u_pm, 1 / 6, 1 / 6, 0.30, 0.50), label="Low", color="#e15759", lw=2)
    axes[0].plot(u_pm, trimf(u_pm, 0.30, 0.55, 0.80), label="Medium", color="#f28e2b", lw=2)
    axes[0].plot(u_pm, trapmf(u_pm, 0.65, 0.82, 1.00, 1.00), label="High", color="#4e79a7", lw=2)
    axes[0].set_title("Input 1: Maximum Probability (P_max)")
    axes[0].set_xlabel("Nilai P_max")
    axes[0].set_ylabel("Derajat Keanggotaan")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    u_mg = np.linspace(0.0, 1.0, 500)
    axes[1].plot(u_mg, trapmf(u_mg, 0.00, 0.00, 0.10, 0.25), label="Low", color="#e15759", lw=2)
    axes[1].plot(u_mg, trimf(u_mg, 0.10, 0.35, 0.60), label="Medium", color="#f28e2b", lw=2)
    axes[1].plot(u_mg, trapmf(u_mg, 0.30, 0.55, 1.00, 1.00), label="High", color="#4e79a7", lw=2)
    axes[1].set_title("Input 2: Probability Margin")
    axes[1].set_xlabel("P_max - P_second")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    u_cf = np.linspace(0.0, 1.0, 500)
    axes[2].plot(u_cf, trapmf(u_cf, 0.0, 0.0, 0.2, 0.4), label="Low", color="#e15759", lw=2)
    axes[2].plot(u_cf, trimf(u_cf, 0.2, 0.5, 0.8), label="Moderate", color="#f28e2b", lw=2)
    axes[2].plot(u_cf, trapmf(u_cf, 0.6, 0.8, 1.0, 1.0), label="High", color="#59a14f", lw=2)
    axes[2].set_title("Output: Activity Confidence")
    axes[2].set_xlabel("Skor Confidence")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    col_rules, col_eval = st.columns([1.1, 1])
    with col_rules:
        st.subheader("Basis Aturan Mamdani (8 Rules)")
        rules_df = pd.DataFrame({
            "Rule": [f"R{i}" for i in range(1, 9)],
            "IF P_max": ["Low", "Low", "Low", "Medium", "Medium", "Medium", "High", "High"],
            "AND Margin": ["Low", "Medium", "High", "Low", "Medium", "High", "Medium", "High"],
            "THEN Confidence": ["Low", "Low", "Moderate", "Low", "Moderate", "High", "High", "High"],
        })
        st.dataframe(rules_df, use_container_width=True, hide_index=True)
        st.caption(
            "*Catatan matematis:* Kombinasi `P_max High` (≥ 0.65) + `Margin Low` (≤ 0.25) mustahil terjadi "
            "karena jika probabilitas tertinggi ≥ 0.65, kelas kedua maksimal 0.35 sehingga margin minimal 0.30."
        )

    with col_eval:
        st.subheader("Validasi FIS pada 2.947 Data Uji Model D Revisi")
        fis_eval_df = pd.DataFrame({
            "Kategori FIS": ["High Confidence", "Moderate Confidence", "Low Confidence"],
            "Total Sampel": [2643, 123, 181],
            "Prediksi Benar": [2446, 72, 99],
            "Prediksi Salah": [197, 51, 82],
            "Akurasi Kategori": ["92.55%", "58.54%", "54.70%"],
        })
        st.dataframe(fis_eval_df, use_container_width=True, hide_index=True)
        st.bar_chart(fis_eval_df.set_index("Kategori FIS")[["Prediksi Benar", "Prediksi Salah"]])

# ==============================================================================
# HALAMAN 7: PREDICTION / SIMULATION (INTERAKTIF REAL-TIME)
# ==============================================================================
elif menu == "7. Prediction / Simulation":
    st.header("7. Simulasi Prediksi Aktivitas & Keputusan Fuzzy (Real-Time)")

    tab_real, tab_manual = st.tabs([
        "📊 Uji Sampel Asli UCI HAR (Model D + E Revisi)",
        "🎛️ Simulasi Manual Probabilitas & Aturan Fuzzy",
    ])

    with tab_real:
        df_d = load_model_d_csv()
        if df_d is None:
            st.warning(
                "File `artifacts/model_d_test_probabilities.csv` belum ditemukan di repositori GitHub. "
                "Unggah file tersebut ke folder `artifacts/` untuk mengaktifkan pengujian 2.947 sampel asli."
            )
        else:
            with st.expander("📚 Sumber Dataset Resmi & Tabel Kunci Jawaban (Ground Truth UCI ID 240)", expanded=False):
                st.markdown(
                    f"""
                    Data uji yang disimulasikan di bawah ini berasal langsung dari **2.947 rekaman sensor smartphone asli**
                    pada dataset resmi **[UCI Human Activity Recognition Using Smartphones (ID 240)]({UCI_PAGE_URL})**
                    ([Unduh arsip ZIP asli]({UCI_ZIP_URL})).
- **Soal Ujian (`test/X_test.txt`):** 2.947 baris berisi 561 angka sensor (disaring GA menjadi **272 fitur** untuk Model D Revisi V2).
- **Kunci Jawaban Asli (`test/y_test.txt`):** Label aktivitas aktual (kode `1–6`) yang dilakukan relawan saat rekaman diambil.
- **Peran Fuzzy (Model E):** Menilai tingkat keyakinan tebakan Model D **tanpa mengintip kunci jawaban**, hanya berdasarkan `P_max` dan `Margin`.
                    """
                )
                col_map, col_gt = st.columns([0.85, 1.45])
                with col_map:
                    st.markdown("**Pemetaan Kode `activity_labels.txt`:**")
                    map_df = pd.DataFrame({
                        "Kode UCI (y_test)": [1, 2, 3, 4, 5, 6],
                        "Indeks Model": [0, 1, 2, 3, 4, 5],
                        "Nama Aktivitas": ACTIVITY_NAMES,
                    })
                    st.dataframe(map_df, use_container_width=True, hide_index=True)

                with col_gt:
                    st.markdown("**Daftar Kunci Jawaban (`test/y_test.txt`) vs Prediksi Model D Revisi:**")
                    gt_df = pd.DataFrame({
                        "Baris y_test": df_d["sample_index"] + 1,
                        "Indeks Sampel": df_d["sample_index"],
                        "Kode UCI": df_d["actual_label"] + 1,
                        "Kunci Jawaban (Aktual)": [ACTIVITY_NAMES[i] for i in df_d["actual_label"]],
                        "Prediksi Model D": [ACTIVITY_NAMES[i] for i in df_d["predicted_label"]],
                        "Status": np.where(df_d["actual_label"] == df_d["predicted_label"], "Benar", "Salah"),
                    })
                    st.dataframe(gt_df, use_container_width=True, hide_index=True, height=230)

            st.write("Pilih sampel data sensor uji asli dari dataset UCI HAR (2.947 sampel) untuk melihat perbandingan **Kunci Jawaban Asli**, **Prediksi Model D Revisi**, dan **Evaluasi Fuzzy Model E**:")
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                filter_status = st.selectbox(
                    "Filter Status Prediksi:",
                    ["Semua Sampel (2.947)", "Hanya Prediksi Benar", "Hanya Prediksi Salah"],
                )
            with col_f2:
                filter_act = st.selectbox(
                    "Filter Aktivitas Aktual:",
                    ["Semua Aktivitas"] + ACTIVITY_NAMES,
                )

            df_filtered = df_d.copy()
            if filter_status == "Hanya Prediksi Benar":
                df_filtered = df_filtered[df_filtered["actual_label"] == df_filtered["predicted_label"]]
            elif filter_status == "Hanya Prediksi Salah":
                df_filtered = df_filtered[df_filtered["actual_label"] != df_filtered["predicted_label"]]

            if filter_act != "Semua Aktivitas":
                act_id = ACTIVITY_NAMES.index(filter_act)
                df_filtered = df_filtered[df_filtered["actual_label"] == act_id]

            if len(df_filtered) == 0:
                st.info("Tidak ada sampel yang cocok dengan kombinasi filter.")
            else:
                sample_idx = st.selectbox(
                    f"Pilih Indeks Sampel Uji (tersedia {len(df_filtered)} sampel):",
                    df_filtered["sample_index"].tolist(),
                )
                row = df_filtered[df_filtered["sample_index"] == sample_idx].iloc[0]
                prob_cols = [f"prob_{a}" for a in ACTIVITY_NAMES]
                probs = row[prob_cols].to_numpy(dtype=float)

                actual_id = int(row["actual_label"])
                pred_id = int(row["predicted_label"])
                actual_name = ACTIVITY_NAMES[actual_id]
                pred_name = ACTIVITY_NAMES[pred_id]
                fis_res = compute_mamdani_fis(probs)

                st.info(
                    f"📌 **Referensi Ground Truth:** Sampel `#{int(sample_idx)}` berasal dari file **`test/y_test.txt` baris ke-{int(sample_idx) + 1}** "
                    f"dengan kode asli UCI = **`{actual_id + 1}` (`{actual_name}`)** | [Verifikasi di Sumber UCI ID 240]({UCI_PAGE_URL})"
                )

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Kunci Jawaban (Aktual)", actual_name)
                r2.metric(
                    "Prediksi Model D",
                    pred_name,
                    "Cocok (Benar)" if actual_name == pred_name else "Keliru (Salah)",
                    delta_color="normal" if actual_name == pred_name else "inverse",
                )
                r3.metric("Skor Fuzzy Confidence", f"{fis_res['score']:.4f}")
                r4.metric("Keputusan Model E", fis_res["category"].replace(" Confidence", ""))

                col_bar, col_info = st.columns([1.3, 1])
                with col_bar:
                    st.subheader("Distribusi Probabilitas 6 Kelas (Output CNN-LSTM)")
                    prob_df = pd.DataFrame({"Probabilitas": probs}, index=ACTIVITY_NAMES)
                    st.bar_chart(prob_df)

                with col_info:
                    st.subheader("Detail Inferensi Mamdani FIS")
                    st.write(f"- **Maximum Probability ($P_{{\\max}}$):** `{fis_res['p_max']:.4f}`")
                    st.write(f"- **Second Probability ($P_2$):** `{fis_res['p_second']:.4f}`")
                    st.write(f"- **Probability Margin:** `{fis_res['margin']:.4f}`")
                    if fis_res["category"] == "High Confidence":
                        st.success("**Status:** High Confidence — Prediksi sangat meyakinkan dan dapat langsung dicatat sistem.")
                    elif fis_res["category"] == "Moderate Confidence":
                        st.warning("**Status:** Moderate Confidence — Prediksi cukup baik namun terdapat kelas pesaing; disarankan pemantauan lanjutan.")
                    else:
                        st.error("**Status:** Low Confidence — Model ragu (kemungkinan fase transisi aktivitas); verifikasi ulang dengan *window* sensor berikutnya.")

    with tab_manual:
        st.write("Uji respons **Mamdani Fuzzy Inference System** secara langsung terhadap berbagai skenario probabilitas:")
        preset = st.radio(
            "Pilih Skenario Cepat:",
            [
                "A — Sangat Meyakinkan (P_max tinggi, margin lebar)",
                "B — Ragu / Transisi (Dua kelas bersaing ketat)",
                "C — Keyakinan Menengah",
                "Custom (Atur Slider Sendiri)",
            ],
            horizontal=True,
        )

        if preset.startswith("A"):
            p_in = np.array([0.01, 0.01, 0.01, 0.06, 0.90, 0.01])
        elif preset.startswith("B"):
            p_in = np.array([0.05, 0.05, 0.05, 0.43, 0.40, 0.02])
        elif preset.startswith("C"):
            p_in = np.array([0.55, 0.25, 0.08, 0.05, 0.04, 0.03])
        else:
            st.caption("Geser bobot probabilitas tiap aktivitas (otomatis dinormalisasi agar total = 1.0):")
            scols = st.columns(3)
            raw_vals = []
            defaults = [0.75, 0.12, 0.05, 0.03, 0.03, 0.02]
            for i, name in enumerate(ACTIVITY_NAMES):
                with scols[i % 3]:
                    raw_vals.append(st.slider(name, 0.0, 1.0, defaults[i], 0.01, key=f"sl_{name}"))
            raw_arr = np.array(raw_vals, dtype=float)
            p_in = raw_arr / raw_arr.sum() if raw_arr.sum() > 0 else np.ones(6) / 6.0

        fis_sim = compute_mamdani_fis(p_in)
        pred_act_sim = ACTIVITY_NAMES[int(np.argmax(p_in))]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Aktivitas Terprediksi", pred_act_sim)
        m2.metric("P_max / Margin", f"{fis_sim['p_max']:.3f} / {fis_sim['margin']:.3f}")
        m3.metric("Activity Confidence", f"{fis_sim['score']:.4f}")
        m4.metric("Kategori FIS", fis_sim["category"].replace(" Confidence", ""))

        st.bar_chart(pd.DataFrame({"Probabilitas Ternormalisasi": p_in}, index=ACTIVITY_NAMES))

# ==============================================================================
# HALAMAN 8: MODEL COMPARISON (ABLATION STUDY)
# ==============================================================================
elif menu == "8. Model Comparison":
    st.header("8. Perbandingan 5 Model Eksperimen (Ablation Study)")

    comp_df = pd.DataFrame({
        "Kode": ["Model A", "Model B", "Model C", "Model D (Revisi)", "Model E (Final)"],
        "Konfigurasi": [
            "Baseline CNN-LSTM",
            "GA + CNN-LSTM",
            "PSO + CNN-LSTM",
            "GA + PSO + 2-Blok CNN-LSTM",
            "Model D Revisi + Mamdani Fuzzy",
        ],
        "Fitur": ["561", "244 (-56,51%)", "561", "272 (-51,52%)", "272 (-51,52%)"],
        "Test Accuracy (%)": [81.51, 86.77, 85.34, 88.80, 88.80],
        "Macro Precision": [0.8100, 0.8658, 0.8582, 0.8877, 0.8877],
        "Macro Recall": [0.8100, 0.8642, 0.8462, 0.8868, 0.8868],
        "Macro F1-Score": [0.8100, 0.8646, 0.8473, 0.8869, 0.8869],
        "Nilai Tambah / Catatan": [
            "Patokan awal tanpa optimasi",
            "Reduksi fitur GA (+5,26% vs Baseline)",
            "Optimasi hyperparameter PSO (+3,83%)",
            "Akurasi mentah tertinggi (+7,29% vs Baseline)",
            "High Conf Acc: 92,55% | ROC-AUC: 0,6911",
        ],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.info(
        "📝 **Catatan Transparansi Perbedaan Jumlah Fitur (Model B: 244 Fitur vs Model D & E Revisi: 272 Fitur):**\n\n"
        "1. **Keterbatasan Artefak & Reproduksibilitas:** Subset **244 fitur (GA Run 2 — Seed 123)** dari eksperimen Minggu 13 tidak tersimpan "
        "secara permanen sebagai berkas artefak di repositori; berkas yang berhasil tersimpan dan diverifikasi di GitHub (`artifacts/ga_selected_features.npy`) "
        "adalah hasil **GA Run 1 — Seed 42 (272 fitur)**. Apabila GA dijalankan ulang di sesi Colab baru, perbedaan presisi *solver* pada *runtime* "
        "menyebabkan daftar fitur yang terpilih sedikit bergeser (tidak 100% identik dengan Model B). Oleh karena itu, demi menjaga integritas dan konsistensi "
        "antara artefak model (`.keras`), daftar fitur (`.npy`), dan hasil evaluasi, Model D & E Revisi menggunakan artefak tersimpan **272 fitur (Seed 42)**.\n"
        "2. **Validitas Teknis:** Subset 272 fitur tetap merupakan hasil resmi eksperimen GA Kelompok A6 (reduksi **51,52%**, membuang 289 fitur redundan), "
        "selaras dengan *global seed* proyek (`SEED = 42`), dan terbukti memberikan representasi spasial-temporal yang lebih kaya bagi arsitektur **2-Blok CNN-LSTM** "
        "hingga mencapai akurasi uji tertinggi **88,80%** dan **High Confidence Fuzzy 92,55%**."
    )

    st.subheader("Visualisasi Perbandingan Test Accuracy (%)")
    chart_acc = comp_df.set_index("Kode")[["Test Accuracy (%)"]]
    st.bar_chart(chart_acc)

    st.markdown("### Analisis Perbandingan & Temuan Kunci")
    st.markdown(
        """
1. **Efektivitas Optimasi terhadap Baseline:** Seluruh model teroptimasi (Model B, C, D, E) konsisten mengungguli **Model A Baseline (81,51%)** dengan lonjakan tertinggi sebesar **+7,29%** pada Model D & E Revisi.
2. **Dampak Revisi PSO Langsung pada Fitur GA (Model D — 88,80%):** Sebelumnya, parameter PSO dicari pada 561 fitur (Model C) lalu dipasang langsung ke subset GA sehingga akurasi Model D awal tertahan di 85,04%. Setelah PSO dijalankan ulang langsung pada ruang 272 fitur terpilih GA (6 partikel, 4 iterasi, 6 epoch/partikel) dipadukan dengan arsitektur **2-Blok Conv1D + LSTM** dan `ReduceLROnPlateau`, akurasi uji melesat menjadi **88,80%** (Macro F1 **0,8869**), melampaui Model B (**86,77%**) sebesar **+2,03%**.
3. **Penguatan Lapisan Validasi Fuzzy (Model E — Sistem Final):** Pada 2.643 sampel berstatus **High Confidence**, akurasi efektif meningkat dari **88,80% menjadi 92,55%** (2.446 benar, hanya 197 galat). Selisih rata-rata skor keyakinan prediksi benar (**0,8115**) terhadap prediksi salah (**0,6311**) melebar menjadi **+0,1804**, membuktikan Mamdani FIS efektif memisahkan prediksi andal dari fase transisi yang meragukan.
        """
    )
