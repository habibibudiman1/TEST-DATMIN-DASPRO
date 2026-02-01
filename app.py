import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from sklearn.preprocessing import StandardScaler

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Prediksi Kepuasan E-Learning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CSS KUSTOM YANG LEBIH MODERN ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main background - Dark Mode */
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
    }
    
    /* Content container - Dark Mode */
    .block-container {
        background-color: #1e1e2e;
        border-radius: 20px;
        padding: 2.5rem;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5);
    }
    
    /* Headers - White for contrast */
    h1 {
        color: #ffffff !important;
        font-weight: 700 !important;
        text-align: center;
        font-size: 2.8rem !important;
        margin-bottom: 0.5rem !important;
        line-height: 1.2 !important;
    }
    
    h2 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    h3 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    h4 {
        color: #cbd5e0 !important;
        font-weight: 600 !important;
    }
    
    .subtitle {
        text-align: center;
        color: #a0aec0 !important;
        font-size: 1.1rem !important;
        margin-bottom: 2.5rem !important;
        font-weight: 500 !important;
        line-height: 1.6 !important;
    }
    
    /* Header container for better spacing */
    .header-container {
        padding: 1.5rem 0 2rem 0;
        margin-bottom: 1rem;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3748 0%, #1a202c 100%);
        padding: 2rem 1rem;
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] h1 {
        color: #ffffff !important;
        text-align: center;
        font-size: 1.8rem !important;
    }
    
    [data-testid="stSidebar"] h2 {
        color: #ffffff !important;
        text-align: center;
        font-size: 1.5rem !important;
        margin: 0 !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox label {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 16px !important;
    }
    
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.2);
        margin: 1.5rem 0;
    }
    
    /* Input labels - WHITE for visibility in dark mode */
    label, .stSlider label, .stRadio label, .stSelectbox label {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 15px !important;
    }
    
    /* Slider styling */
    .stSlider {
        padding: 1rem 0;
    }
    
    .stSlider > div > div > div {
        background-color: #667eea !important;
    }
    
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background-color: #667eea !important;
        box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.2);
    }
    
    .stSlider div, .stSlider span {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    /* Radio buttons - Dark Mode */
    .stRadio > div {
        background-color: #2d3748;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #4a5568;
    }
    
    .stRadio label {
        color: #ffffff !important;
    }
    
    /* Button styling - Dark Mode */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff !important;
        font-size: 18px;
        font-weight: 700;
        padding: 1rem 2rem;
        border-radius: 12px;
        border: none;
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.6);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Metric cards - Dark Mode */
    .metric-card {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        text-align: center;
        border: 2px solid #4a5568;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.4);
    }
    
    .metric-card h2 {
        font-size: 2.5rem;
        margin: 1rem 0;
        font-weight: 700;
        color: #ffffff !important;
    }
    
    .metric-card p {
        color: #a0aec0 !important;
        font-size: 1.1rem;
        margin: 0;
    }
    
    /* Success card - Dark Mode */
    .success-card {
        border-left: 6px solid #48bb78;
        background: linear-gradient(135deg, #1a3a2a 0%, #0d2818 100%);
    }
    
    .success-card h2 {
        color: #68d391 !important;
    }
    
    /* Error card - Dark Mode */
    .error-card {
        border-left: 6px solid #f56565;
        background: linear-gradient(135deg, #3a1a1a 0%, #280d0d 100%);
    }
    
    .error-card h2 {
        color: #fc8181 !important;
    }
    
    /* Section containers - Dark Mode */
    .section-container {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        border: 2px solid #4a5568;
    }
    
    .section-container h3 {
        color: #e2e8f0 !important;
        margin-bottom: 1.5rem !important;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 15px;
        border-radius: 10px;
    }
    
    /* Info boxes - Dark Mode */
    .stInfo {
        background-color: #1a365d !important;
        border-left: 4px solid #4299e1 !important;
        color: #bee3f8 !important;
        padding: 1rem;
        border-radius: 8px;
    }
    
    .stSuccess {
        background-color: #1a3a2a !important;
        border-left: 4px solid #48bb78 !important;
        color: #c6f6d5 !important;
    }
    
    .stWarning {
        background-color: #3d2a1a !important;
        border-left: 4px solid #ed8936 !important;
        color: #feebc8 !important;
    }
    
    .stError {
        background-color: #3a1a1a !important;
        border-left: 4px solid #f56565 !important;
        color: #fed7d7 !important;
    }
    
    /* Divider - Dark Mode */
    hr {
        border: none;
        border-top: 3px solid #4a5568;
        margin: 2rem 0;
    }
    
    /* Animation */
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .animate-slide {
        animation: slideIn 0.5s ease-out;
    }
    
    /* Insight box - Dark Mode */
    .insight-box {
        background: linear-gradient(135deg, #3d2a1a 0%, #2d1f14 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #f39c12;
        margin: 1rem 0;
    }
    
    .insight-box h4 {
        color: #f6c744 !important;
        margin: 0 0 0.5rem 0;
        font-weight: 700;
    }
    
    /* Stats badge */
    .stats-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 0.25rem;
    }
    
    /* Sidebar logo container */
    .sidebar-logo {
        text-align: center;
        margin-bottom: 1.5rem;
        padding: 1rem 0;
    }
    
    .sidebar-logo img {
        border-radius: 50%;
        box-shadow: 0 4px 12px rgba(255, 255, 255, 0.15);
        transition: transform 0.3s ease;
    }
    
    .sidebar-logo img:hover {
        transform: scale(1.05);
    }
    
    /* Remove streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Metrics styling - Dark Mode */
    [data-testid="stMetricLabel"] {
        color: #a0aec0 !important;
        font-weight: 600 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stMetricDelta"] {
        color: #a0aec0 !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. LOAD MODEL & SCALER ---
@st.cache_resource
def load_resources():
    try:
        models = {
            'Logistic Regression': joblib.load('logistic_regression_model.joblib'),
            'Random Forest': joblib.load('random_forest_model.joblib'),
            'SVM': joblib.load('svm_model.joblib')
        }
        scaler = joblib.load('scaler.joblib')
        return models, scaler
    except FileNotFoundError:
        st.error("⚠️ File model (.joblib) tidak ditemukan. Pastikan file berada di direktori yang sama.")
        return None, None

models, scaler = load_resources()

# Fitur yang diharapkan model
expected_features = [
    'frekuensi_login', 
    'kualitas_materi', 
    'kemudahan_penggunaan', 
    'stabilitas_aplikasi', 
    'interaksi_pengajar', 
    'jenis_kelamin_L', 
    'jenis_kelamin_P'
]

# --- 4. FUNGSI PREDIKSI ---
def predict_satisfaction(inputs, model_name):
    if models is None:
        return None, 0

    data = {
        'frekuensi_login': [inputs['frekuensi_login']],
        'kualitas_materi': [inputs['kualitas_materi']],
        'kemudahan_penggunaan': [inputs['kemudahan_penggunaan']],
        'stabilitas_aplikasi': [inputs['stabilitas_aplikasi']],
        'interaksi_pengajar': [inputs['interaksi_pengajar']],
        'jenis_kelamin_L': [1 if inputs['jenis_kelamin'] == 'L' else 0],
        'jenis_kelamin_P': [1 if inputs['jenis_kelamin'] == 'P' else 0]
    }
    
    input_df = pd.DataFrame(data)
    input_df = input_df[expected_features]
    input_scaled = scaler.transform(input_df)
    
    selected_model = models[model_name]
    prediction = selected_model.predict(input_scaled)[0]
    
    probability = 0.0
    try:
        probs = selected_model.predict_proba(input_scaled)
        probability = np.max(probs)
    except:
        probability = 0.0

    return prediction, probability

# --- 5. UI: SIDEBAR ---
with st.sidebar:
    # Logo dengan styling yang lebih baik
    st.markdown(
        """
        <div class="sidebar-logo">
            <img src="https://cdn-icons-png.flaticon.com/512/3413/3413535.png" width="100">
        </div>
        """, unsafe_allow_html=True
    )
    
    st.markdown("<h2>Muhamad Habibi Budiman</h2>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center;'>102022300226</h3>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    
    model_choice = st.selectbox(
        "🧠 Pilih Algoritma Model", 
        ['Logistic Regression', 'Random Forest', 'SVM']
    )
    
    # Model info
    model_info = {
        'Logistic Regression': {
            'desc': 'Model klasifikasi linear yang cepat dan interpretable',
            'icon': '📊'
        },
        'Random Forest': {
            'desc': 'Ensemble learning dengan akurasi tinggi',
            'icon': '🌳'
        },
        'SVM': {
            'desc': 'Support Vector Machine untuk klasifikasi kompleks',
            'icon': '🎯'
        }
    }
    
    info = model_info[model_choice]
    st.info(f"""
    **{info['icon']} {model_choice}**
    
    {info['desc']}
    """)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    st.markdown("""
    ### 📖 Petunjuk Penggunaan
    
    1. 📝 Isi formulir penilaian
    2. 🎯 Pilih model ML
    3. 🚀 Klik tombol analisis
    4. 📊 Lihat hasil prediksi
    """)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption("Sistem Prediksi Kepuasan Pengguna")

# --- 6. UI: MAIN CONTENT - HEADER YANG LEBIH RAPI ---
st.markdown("""
<div class="header-container">
    <h1>🎓 Prediksi Tingkat Kepuasan Pengguna Aplikasi Pembelajaran Daring</h1>
    <p class='subtitle'>Analisis Prediktif Berbasis Machine Learning untuk Mengukur Tingkat Kepuasan Pengguna</p>
</div>
""", unsafe_allow_html=True)



col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 👤 Profil Pengguna")
    jenis_kelamin = st.radio(
        "Jenis Kelamin", 
        ['L', 'P'], 
        horizontal=True, 
        format_func=lambda x: "🚹 Laki-laki" if x == 'L' else "🚺 Perempuan"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    frekuensi_login = st.slider(
        "🔄 Frekuensi Login (per minggu)", 
        1, 7, 4, 
        help="Seberapa sering pengguna login dalam seminggu?"
    )

with col2:
    st.markdown("### 📱 Pengalaman Aplikasi")
    stabilitas_aplikasi = st.slider(
        "⚡ Stabilitas Aplikasi", 
        1, 5, 4, 
        help="Penilaian terhadap kestabilan dan performa aplikasi"
    )
    
    kemudahan_penggunaan = st.slider(
        "🖱️ Kemudahan Penggunaan", 
        1, 5, 4, 
        help="Seberapa user-friendly interface aplikasi?"
    )

st.markdown("</div>", unsafe_allow_html=True)


st.markdown("### 📚 Kualitas Konten & Interaksi")

col3, col4 = st.columns(2, gap="large")

with col3:
    kualitas_materi = st.slider(
        "📖 Kualitas Materi Pembelajaran", 
        1, 5, 4,
        help="Penilaian terhadap kualitas konten pembelajaran"
    )

with col4:
    interaksi_pengajar = st.slider(
        "👨‍🏫 Interaksi dengan Pengajar", 
        1, 5, 4,
        help="Kualitas komunikasi dan interaksi dengan pengajar"
    )

st.markdown("</div>", unsafe_allow_html=True)

# Dictionary input
user_inputs = {
    'frekuensi_login': frekuensi_login,
    'kualitas_materi': kualitas_materi,
    'kemudahan_penggunaan': kemudahan_penggunaan,
    'stabilitas_aplikasi': stabilitas_aplikasi,
    'interaksi_pengajar': interaksi_pengajar,
    'jenis_kelamin': jenis_kelamin
}

st.markdown("<hr>", unsafe_allow_html=True)

# --- 7. RINGKASAN INPUT ---
st.markdown("### 📋 Ringkasan Data Input")

summary_col1, summary_col2, summary_col3, summary_col4, summary_col5 = st.columns(5)

with summary_col1:
    st.metric(
        label="Frekuensi Login",
        value=f"{frekuensi_login}x",
        delta="per minggu"
    )

with summary_col2:
    st.metric(
        label="Kualitas Materi",
        value=f"{kualitas_materi}/5",
        delta=f"{'⭐' * kualitas_materi}"
    )

with summary_col3:
    st.metric(
        label="Kemudahan",
        value=f"{kemudahan_penggunaan}/5",
        delta=f"{'⭐' * kemudahan_penggunaan}"
    )

with summary_col4:
    st.metric(
        label="Stabilitas",
        value=f"{stabilitas_aplikasi}/5",
        delta=f"{'⭐' * stabilitas_aplikasi}"
    )

with summary_col5:
    st.metric(
        label="Interaksi",
        value=f"{interaksi_pengajar}/5",
        delta=f"{'⭐' * interaksi_pengajar}"
    )

st.markdown("<hr>", unsafe_allow_html=True)

# --- 8. BUTTON & RESULT SECTION ---
_, col_btn, _ = st.columns([1, 2, 1])

with col_btn:
    predict_btn = st.button("🔍 Analisis Kepuasan Sekarang", use_container_width=True)

if predict_btn:
    with st.spinner('🔄 Sedang memproses data dan melakukan prediksi...'):
        time.sleep(1.5)
        prediction, probability = predict_satisfaction(user_inputs, model_choice)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## 🎯 Hasil Analisis Prediksi")
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Layout hasil
    res_col1, res_col2 = st.columns([1, 1], gap="large")
    
    # CSS untuk container yang sama tinggi
    st.markdown("""
    <style>
    .result-container {
        min-height: 570px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .confidence-container {
        min-height: 350px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    with res_col1:
        if prediction == 1:
            st.balloons()
            st.markdown(
                """
                <div class="metric-card success-card animate-slide result-container">
                    <h2>😊 PUAS</h2>
                    <p style="font-size: 1.2rem; font-weight: 600;">Pengguna Diprediksi Merasa Puas</p>
                    <p style="margin-top: 1rem;">Pengalaman pengguna menunjukkan indikator positif terhadap platform pembelajaran</p>
                </div>
                """, unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div class="metric-card error-card animate-slide result-container">
                    <h2>😞 TIDAK PUAS</h2>
                    <p style="font-size: 1.2rem; font-weight: 600;">Pengguna Diprediksi Merasa Tidak Puas</p>
                    <p style="margin-top: 1rem;">Perlu dilakukan evaluasi dan perbaikan pada beberapa aspek</p>
                </div>
                """, unsafe_allow_html=True
            )
            
    with res_col2:
        st.markdown(f"#### 📊 Tingkat Keyakinan Model")
        st.markdown(f"**Model yang digunakan:** `{model_choice}`")
        st.markdown("<br>", unsafe_allow_html=True)
        
        if probability > 0:
            # Get both probabilities from the model
            try:
                # Create data dictionary with proper features
                data = {
                    'frekuensi_login': [user_inputs['frekuensi_login']],
                    'kualitas_materi': [user_inputs['kualitas_materi']],
                    'kemampuan_penggunaan': [user_inputs['kemampuan_penggunaan']],
                    'stabilitas_aplikasi': [user_inputs['stabilitas_aplikasi']],
                    'interaksi_pengajar': [user_inputs['interaksi_pengajar']],
                    'jenis_kelamin_L': [1 if user_inputs['jenis_kelamin'] == 'L' else 0],
                    'jenis_kelamin_P': [1 if user_inputs['jenis_kelamin'] == 'P' else 0]
                }
                input_df = pd.DataFrame(data)[expected_features]
                input_scaled = scaler.transform(input_df)
                probs = models[model_choice].predict_proba(input_scaled)
                prob_puas = probs[0][1]  # Probability of 'Puas' (class 1)
                prob_tidak_puas = probs[0][0]  # Probability of 'Tidak Puas' (class 0)
            except Exception as e:
                prob_puas = probability if prediction == 1 else 0
                prob_tidak_puas = probability if prediction == 0 else 0
            
            # Visualisasi tingkat kepercayaan untuk kedua kelas
            st.markdown("""
            <style>
            .confidence-bar-container {
                background-color: #2d3748;
                border-radius: 10px;
                padding: 1rem;
                margin: 0.5rem 0;
            }
            .confidence-label {
                font-weight: 600;
                margin-bottom: 0.25rem;
            }
            .confidence-value {
                font-weight: 700;
                font-size: 1.1rem;
            }
            </style>
            """, unsafe_allow_html=True)
            
            st.markdown("##### Probabilitas Tiap Kelas")
            
            # Progress bars for each class
            st.markdown(f"""
            <div class="confidence-bar-container">
                <div class="confidence-label" style="color: #fc8181;">😞 Tidak Puas</div>
                <div style="background-color: #1a202c; height: 20px; border-radius: 10px; overflow: hidden;">
                    <div style="width: {prob_tidak_puas*100}%; background: linear-gradient(90deg, #f56565, #e53e3e); height: 100%;"></div>
                </div>
                <div class="confidence-value" style="color: #fc8181;">{prob_tidak_puas*100:.1f}%</div>
            </div>
            
            <div class="confidence-bar-container">
                <div class="confidence-label" style="color: #68d391;">😊 Puas</div>
                <div style="background-color: #1a202c; height: 20px; border-radius: 10px; overflow: hidden;">
                    <div style="width: {prob_puas*100}%; background: linear-gradient(90deg, #48bb78, #38a169); height: 100%;"></div>
                </div>
                <div class="confidence-value" style="color: #68d391;">{prob_puas*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence level indicator
            confidence_level = ""
            confidence_color = ""
            if probability >= 0.9:
                confidence_level = "🎯 Sangat Tinggi"
                confidence_color = "#68d391"
            elif probability >= 0.75:
                confidence_level = "✅ Tinggi"
                confidence_color = "#4299e1"
            elif probability >= 0.6:
                confidence_level = "⚠️ Sedang"
                confidence_color = "#f6ad55"
            else:
                confidence_level = "❗ Rendah - Perlu Hati-hati"
                confidence_color = "#fc8181"
            
            st.markdown(f"""
            <div style="background-color: {confidence_color}20; padding: 1rem; border-radius: 12px; border-left: 5px solid {confidence_color}; margin-top: 1rem;">
                <h4 style="color: {confidence_color}; margin: 0;">📌 Tingkat Kepercayaan Model: {confidence_level}</h4>
                <p style="margin: 0.5rem 0 0 0; color: #e2e8f0; font-size: 1rem;">
                    Keyakinan keseluruhan: <strong>{probability*100:.1f}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Model ini tidak menyediakan probabilitas numerik (hanya label kelas).")
    
    # Insight Section
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("### 💡 Insight & Rekomendasi")
    
    insight_cols = st.columns(4)
    
    with insight_cols[0]:
        if kualitas_materi >= 4:
            st.success("**📚 Kualitas Materi**\n\n✅ Skor: {}/5 - Konten pembelajaran sangat baik\n\n💡 **Tips:** Pertahankan dan tingkatkan dengan materi terbaru".format(kualitas_materi))
        elif kualitas_materi >= 3:
            st.warning("**📚 Kualitas Materi**\n\n⚠️ Skor: {}/5 - Masih ada ruang untuk perbaikan\n\n💡 **Rekomendasi:** Tambahkan contoh kasus dan latihan".format(kualitas_materi))
        else:
            st.error("**📚 Kualitas Materi**\n\n❌ Skor: {}/5 - Perlu peningkatan segera\n\n💡 **Rekomendasi:** Review dan update materi secara berkala".format(kualitas_materi))
    
    with insight_cols[1]:
        if stabilitas_aplikasi >= 4:
            st.success("**⚡ Stabilitas Aplikasi**\n\n✅ Skor: {}/5 - Performa aplikasi sangat stabil\n\n💡 **Tips:** Monitor regularly dan lakukan maintenance rutin".format(stabilitas_aplikasi))
        elif stabilitas_aplikasi >= 3:
            st.warning("**⚡ Stabilitas Aplikasi**\n\n⚠️ Skor: {}/5 - Perlu optimasi performa\n\n💡 **Rekomendasi:** Cache optimization dan CDN".format(stabilitas_aplikasi))
        else:
            st.error("**⚡ Stabilitas Aplikasi**\n\n❌ Skor: {}/5 - Perlu perbaikan infrastruktur\n\n💡 **Rekomendasi:** Upgrade server dan optimasi kode".format(stabilitas_aplikasi))
    
    with insight_cols[2]:
        if interaksi_pengajar >= 4:
            st.success("**👨‍🏫 Interaksi Pengajar**\n\n✅ Skor: {}/5 - Interaksi sangat responsif\n\n💡 **Tips:** Pertahankan responsivitas tinggi".format(interaksi_pengajar))
        elif interaksi_pengajar >= 3:
            st.warning("**👨‍🏫 Interaksi Pengajar**\n\n⚠️ Skor: {}/5 - Perlu lebih responsif\n\n💡 **Rekomendasi:** Gunakan chatbot untuk respons cepat".format(interaksi_pengajar))
        else:
            st.error("**👨‍🏫 Interaksi Pengajar**\n\n❌ Skor: {}/5 - Perlu peningkatan komunikasi\n\n💡 **Rekomendasi:** Jadwalkan sesi Q&A rutin".format(interaksi_pengajar))
    
    with insight_cols[3]:
        if kemudahan_penggunaan >= 4:
            st.success("**🖱️ Kemudahan Penggunaan**\n\n✅ Skor: {}/5 - Interface sangat user-friendly\n\n💡 **Tips:** Pertahankan pengalaman pengguna yang intuitif".format(kemudahan_penggunaan))
        elif kemudahan_penggunaan >= 3:
            st.warning("**🖱️ Kemudahan Penggunaan**\n\n⚠️ Skor: {}/5 - Masih ada ruang untuk perbaikan UI/UX\n\n💡 **Rekomendasi:** Sederhanakan navigasi dan percantik tampilan".format(kemudahan_penggunaan))
        else:
            st.error("**🖱️ Kemudahasaan Penggunaan**\n\n❌ Skor: {}/5 - Perlu perbaikan signifikan\n\n💡 **Rekomendasi:** Redesign UI/UX yang lebih intuitif".format(kemudahan_penggunaan))
    
    # Overall recommendation
    st.markdown("<br>", unsafe_allow_html=True)
    
    avg_score = (kualitas_materi + kemudahan_penggunaan + stabilitas_aplikasi + interaksi_pengajar) / 4
    
    # Calculate scores for each category
    app_score = (kemudahan_penggunaan + stabilitas_aplikasi) / 2
    content_score = (kualitas_materi + interaksi_pengajar) / 2
    
    # Priority order based on lowest scores
    priorities = [
        ('frekuensi_login', frekuensi_login, 'Frekuensi Login', 'Tingkatkan engagement dengan fitur interaktif'),
        ('kualitas_materi', kualitas_materi, 'Kualitas Materi', 'Review dan update konten pembelajaran'),
        ('kemudahan_penggunaan', kemudahan_penggunaan, 'Kemudahan Penggunaan', 'Sederhanakan UI/UX dan navigasi'),
        ('stabilitas_aplikasi', stabilitas_aplikasi, 'Stabilitas Aplikasi', 'Perbaiki performa dan keandalan sistem'),
        ('interaksi_pengajar', interaksi_pengajar, 'Interaksi Pengajar', 'Tingkatkan komunikasi dan feedback'),
    ]
    
    # Sort by score (lowest first)
    priorities_sorted = sorted(priorities, key=lambda x: x[1])
    
    if prediction == 1:
        st.success(f"""
        ### ✨ Kesimpulan Keseluruhan
        
        🎉 **Selamat! Pengguna Diprediksi PUAS**
        
        Platform pembelajaran menunjukkan performa yang **baik** dengan rata-rata skor **{avg_score:.1f}/5**. 
        
        **📊 Ringkasan Skor:**
        - Aplikasi: {app_score:.1f}/5
        - Konten: {content_score:.1f}/5
        
        **✅ Rekomendasi:** Pertahankan kualitas layanan dan terus berinovasi untuk memberikan pengalaman belajar yang lebih baik!
        """)
    else:
        st.error(f"""
        ### ⚠️ Kesimpulan Keseluruhan
        
        ⚠️ **Pengguna Diprediksi TIDAK PUAS**
        
        Platform pembelajaran memerlukan **perbaikan** dengan rata-rata skor **{avg_score:.1f}/5**.
        
        **📊 Ringkasan Skor:**
        - Aplikasi: {app_score:.1f}/5
        - Konten: {content_score:.1f}/5
        
        **🔴 Prioritas Utama Perbaikan:**
        1. **{priorities_sorted[0][2]}** (Skor: {priorities_sorted[0][1]}/5) - {priorities_sorted[0][3]}
        2. **{priorities_sorted[1][2]}** (Skor: {priorities_sorted[1][1]}/5) - {priorities_sorted[1][3]}
        3. **{priorities_sorted[2][2]}** (Skor: {priorities_sorted[2][1]}/5) - {priorities_sorted[2][3]}
        
        **❗ Rekomendasi:** Prioritaskan perbaikan pada aspek-aspek krusial yang telah diidentifikasi untuk meningkatkan kepuasan pengguna.
        """)

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #718096; padding: 1rem 0;'>
    <p style='font-size: 0.9rem; margin: 0; font-weight: 500;'>
        Muhamad Habibi Budiman - Daspro Laboartory 2026
    </p>
</div>
""", unsafe_allow_html=True)