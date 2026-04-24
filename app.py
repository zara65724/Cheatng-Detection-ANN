import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Exam Cheating Detection System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    /* Gradient header */
    .hero-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        border: 1px solid #2d3561;
        text-align: center;
    }
    .hero-header h1 {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #e94560, #f5a623, #00d4ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-header p {
        color: #8892b0;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2d2d44);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #3d3d5c;
        text-align: center;
    }
    .metric-card .label {
        color: #8892b0;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }

    /* Prediction result */
    .result-safe {
        background: linear-gradient(135deg, #0d2818, #1a4731);
        border: 2px solid #00d97e;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    .result-cheat {
        background: linear-gradient(135deg, #2d0f1e, #4a1530);
        border: 2px solid #e94560;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .result-subtitle {
        color: #8892b0;
        font-size: 0.95rem;
    }

    /* Section header */
    .section-title {
        color: #ccd6f6;
        font-size: 1.2rem;
        font-weight: 600;
        border-left: 4px solid #e94560;
        padding-left: 0.8rem;
        margin-bottom: 1rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0d1117;
        border-right: 1px solid #2d3561;
    }

    /* Input styling */
    .stSlider > div > div { color: #ccd6f6; }

    /* Table */
    .stDataFrame { border-radius: 10px; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #1e1e2e;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #8892b0;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #e94560, #c62a47) !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Model ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

FEATURES = [
    'study_hours', 'screen_time_minutes', 'tab_switches', 'copy_paste_count',
    'suspicious_clicks', 'face_visibility', 'noise_level',
    'exam_duration_minutes', 'eye_movement_score'
]

# ─── Detection Function ───────────────────────────────────────────────────────
def detect_cheating(study_hours, screen_time_minutes, tab_switches,
                    copy_paste_count, suspicious_clicks, face_visibility,
                    noise_level, exam_duration_minutes, eye_movement_score):
    data = np.array([[study_hours, screen_time_minutes, tab_switches,
                      copy_paste_count, suspicious_clicks, face_visibility,
                      noise_level, exam_duration_minutes, eye_movement_score]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0]
    return int(prediction), float(probability[1])

# ─── Hero Header ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>🎓 Exam Cheating Detection System</h1>
    <p>ANN-Powered Real-Time Behavioral Analysis | MLPClassifier · scikit-learn</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 Navigation")
    page = st.radio("", ["🔍 Single Prediction", "📊 Batch Analysis", "📈 Model Performance", "ℹ️ About"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🧠 Model Info")
    st.markdown("""
    <div style="background:#1e1e2e;border-radius:10px;padding:1rem;font-size:0.85rem;color:#8892b0;">
    <b style="color:#ccd6f6;">Architecture</b><br>
    Input → 128 → 64 → 32 → Output<br><br>
    <b style="color:#ccd6f6;">Activation</b>: ReLU<br>
    <b style="color:#ccd6f6;">Optimizer</b>: Adam<br>
    <b style="color:#ccd6f6;">Dataset</b>: 6,000 records<br>
    <b style="color:#ccd6f6;">Features</b>: 9 behavioral
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SINGLE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
if "Single Prediction" in page:
    st.markdown('<div class="section-title">Enter Student Behavior Data</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        study_hours = st.slider("📚 Study Hours", 1.0, 6.0, 3.5, 0.1)
        tab_switches = st.slider("🔁 Tab Switches", 0, 50, 5)
        face_visibility = st.slider("👁️ Face Visibility (%)", 0, 100, 80)

    with col2:
        screen_time = st.slider("🖥️ Screen Time (min)", 90, 240, 150)
        copy_paste = st.slider("📋 Copy-Paste Count", 0, 30, 2)
        noise_level = st.slider("🔊 Noise Level (dB)", 0, 100, 30)

    with col3:
        suspicious_clicks = st.slider("🖱️ Suspicious Clicks", 0, 50, 3)
        exam_duration = st.slider("⏱️ Exam Duration (min)", 60, 180, 120)
        eye_movement = st.slider("👀 Eye Movement Score", 0.0, 1.0, 0.3, 0.01)

    st.markdown("")
    col_btn = st.columns([1, 1, 1])
    with col_btn[1]:
        predict_btn = st.button("🔍 Analyze Student", use_container_width=True, type="primary")

    if predict_btn:
        result, prob = detect_cheating(
            study_hours, screen_time, tab_switches, copy_paste,
            suspicious_clicks, face_visibility, noise_level, exam_duration, eye_movement
        )

        st.markdown("---")
        r1, r2, r3 = st.columns([1, 2, 1])
        with r2:
            if result == 1:
                st.markdown(f"""
                <div class="result-cheat">
                    <div style="font-size:3rem">🚨</div>
                    <div class="result-title" style="color:#e94560;">CHEATING DETECTED</div>
                    <div class="result-subtitle">Suspicious behavior patterns identified</div>
                    <div style="margin-top:1rem;background:#3d0f1e;border-radius:8px;padding:0.8rem;">
                        <span style="color:#e94560;font-size:1.5rem;font-weight:700;">{prob*100:.1f}%</span>
                        <span style="color:#8892b0;font-size:0.85rem;margin-left:0.5rem;">Cheating Probability</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <div style="font-size:3rem">✅</div>
                    <div class="result-title" style="color:#00d97e;">NO CHEATING DETECTED</div>
                    <div class="result-subtitle">Student behavior appears normal</div>
                    <div style="margin-top:1rem;background:#0d2818;border-radius:8px;padding:0.8rem;">
                        <span style="color:#00d97e;font-size:1.5rem;font-weight:700;">{(1-prob)*100:.1f}%</span>
                        <span style="color:#8892b0;font-size:0.85rem;margin-left:0.5rem;">Clean Probability</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Gauge chart
        st.markdown("")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Cheating Risk Score", 'font': {'color': '#ccd6f6', 'size': 16}},
            number={'suffix': "%", 'font': {'color': '#e94560' if result == 1 else '#00d97e', 'size': 36}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#8892b0'},
                'bar': {'color': '#e94560' if result == 1 else '#00d97e'},
                'bgcolor': '#1e1e2e',
                'bordercolor': '#3d3d5c',
                'steps': [
                    {'range': [0, 40], 'color': '#0d2818'},
                    {'range': [40, 70], 'color': '#2d2010'},
                    {'range': [70, 100], 'color': '#2d0f1e'}
                ],
                'threshold': {'line': {'color': '#f5a623', 'width': 3}, 'thickness': 0.8, 'value': 50}
            }
        ))
        fig.update_layout(
            height=280,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#ccd6f6'}
        )
        st.plotly_chart(fig, use_container_width=True)

        # Feature bar
        st.markdown('<div class="section-title">Input Feature Summary</div>', unsafe_allow_html=True)
        vals = [study_hours, screen_time, tab_switches, copy_paste,
                suspicious_clicks, face_visibility, noise_level, exam_duration, eye_movement]
        labels = ['Study Hrs', 'Screen Time', 'Tab Switches', 'Copy-Paste',
                  'Suspicious Clicks', 'Face Visibility', 'Noise Level', 'Exam Duration', 'Eye Movement']
        fig2 = px.bar(x=labels, y=vals, color=vals,
                      color_continuous_scale=['#00d97e', '#f5a623', '#e94560'])
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#ccd6f6'}, height=280,
            xaxis={'gridcolor': '#2d3561'}, yaxis={'gridcolor': '#2d3561'},
            coloraxis_showscale=False, margin=dict(t=20, b=20)
        )
        st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — BATCH ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Batch Analysis" in page:
    st.markdown('<div class="section-title">Upload Student Dataset for Batch Prediction</div>', unsafe_allow_html=True)
    st.markdown("Upload a CSV with columns: `study_hours, screen_time_minutes, tab_switches, copy_paste_count, suspicious_clicks, face_visibility, noise_level, exam_duration_minutes, eye_movement_score`")

    uploaded = st.file_uploader("📂 Upload CSV", type=["csv"])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        if all(f in df_up.columns for f in FEATURES):
            X_up = scaler.transform(df_up[FEATURES])
            preds = model.predict(X_up)
            probs = model.predict_proba(X_up)[:, 1]
            df_up['Prediction'] = ['🚨 CHEATING' if p == 1 else '✅ CLEAN' for p in preds]
            df_up['Risk Score (%)'] = (probs * 100).round(1)

            # Summary metrics
            total = len(df_up)
            cheaters = int(preds.sum())
            clean = total - cheaters
            c1, c2, c3, c4 = st.columns(4)
            for col, label, val, color in zip(
                [c1, c2, c3, c4],
                ['Total Students', 'Cheating Detected', 'Clean Students', 'Detection Rate'],
                [total, cheaters, clean, f"{cheaters/total*100:.1f}%"],
                ['#00d4ff', '#e94560', '#00d97e', '#f5a623']
            ):
                col.markdown(f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value" style="color:{color}">{val}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("")
            # Pie chart
            fig_pie = px.pie(
                values=[clean, cheaters], names=['Clean', 'Cheating'],
                color_discrete_sequence=['#00d97e', '#e94560'],
                hole=0.5
            )
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', font={'color': '#ccd6f6'},
                height=300, margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.markdown('<div class="section-title">Detailed Results</div>', unsafe_allow_html=True)
            st.dataframe(
                df_up[['Risk Score (%)','Prediction'] + FEATURES].sort_values('Risk Score (%)', ascending=False),
                use_container_width=True
            )

            csv_out = df_up.to_csv(index=False).encode()
            st.download_button("⬇️ Download Results CSV", csv_out, "cheating_results.csv", "text/csv")
        else:
            st.error("❌ Missing required columns. Please check your CSV format.")
    else:
        st.info("👆 Upload a CSV file to run batch predictions on multiple students at once.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif "Model Performance" in page:
    st.markdown('<div class="section-title">Model Evaluation Metrics</div>', unsafe_allow_html=True)

    # Load data for eval
    @st.cache_data
    def get_eval():
        df = pd.read_csv("cheating_detection_6000.csv")
        X = df[FEATURES]; y = df['cheating_label']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_test_sc = scaler.transform(X_test)
        preds = model.predict(X_test_sc)
        probs = model.predict_proba(X_test_sc)[:, 1]
        return y_test, preds, probs

    try:
        y_test, preds, probs = get_eval()
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True)
        cm = confusion_matrix(y_test, preds)

        # Metrics row
        c1, c2, c3, c4 = st.columns(4)
        metrics_data = [
            ("Accuracy", f"{acc*100:.1f}%", "#00d4ff"),
            ("Precision", f"{report['1']['precision']*100:.1f}%", "#00d97e"),
            ("Recall", f"{report['1']['recall']*100:.1f}%", "#f5a623"),
            ("F1 Score", f"{report['1']['f1-score']*100:.1f}%", "#e94560"),
        ]
        for col, (label, val, color) in zip([c1, c2, c3, c4], metrics_data):
            col.markdown(f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value" style="color:{color}">{val}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm, x=['Predicted Clean', 'Predicted Cheating'],
                y=['Actual Clean', 'Actual Cheating'],
                colorscale=[[0,'#0d2818'],[0.5,'#0f3460'],[1,'#e94560']],
                text=cm, texttemplate="%{text}", textfont={"size": 20, "color": "white"},
                showscale=False
            ))
            fig_cm.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font={'color': '#ccd6f6'}, height=320, margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_right:
            st.markdown('<div class="section-title">Class Distribution (Test Set)</div>', unsafe_allow_html=True)
            vc = pd.Series(y_test).value_counts()
            fig_dist = px.bar(
                x=['Clean (0)', 'Cheating (1)'], y=[vc[0], vc[1]],
                color=['Clean', 'Cheating'], color_discrete_map={'Clean': '#00d97e', 'Cheating': '#e94560'}
            )
            fig_dist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font={'color': '#ccd6f6'}, height=320, showlegend=False,
                xaxis={'gridcolor': '#2d3561'}, yaxis={'gridcolor': '#2d3561'},
                margin=dict(t=20, b=20)
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    except Exception as e:
        st.warning("📊 Evaluation requires `cheating_detection_6000.csv` in the project folder.")
        st.error(str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
elif "About" in page:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e1e2e,#2d2d44);border-radius:16px;padding:2rem;border:1px solid #3d3d5c;">
        <h2 style="color:#ccd6f6;margin:0 0 1rem 0;">🎓 About This Project</h2>
        <p style="color:#8892b0;line-height:1.8;">
        This system uses an <b style="color:#00d4ff;">Artificial Neural Network (MLPClassifier)</b> to detect 
        cheating behavior in online exams based on 9 behavioral features collected during the exam session.
        </p>
        <hr style="border-color:#3d3d5c;margin:1.5rem 0;">
        <h3 style="color:#ccd6f6;">🧠 Model Architecture</h3>
        <div style="background:#0f1117;border-radius:10px;padding:1rem;font-family:monospace;color:#00d4ff;font-size:0.9rem;">
        Input (9) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Output(Sigmoid)
        </div>
        <hr style="border-color:#3d3d5c;margin:1.5rem 0;">
        <h3 style="color:#ccd6f6;">📊 Features Used</h3>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;margin-top:0.5rem;">
    """ + "".join([f'<div style="background:#0f1117;border-radius:8px;padding:0.5rem 0.8rem;color:#8892b0;font-size:0.9rem;">• {f.replace("_"," ").title()}</div>' 
                   for f in FEATURES]) + """
        </div>
        <hr style="border-color:#3d3d5c;margin:1.5rem 0;">
        <h3 style="color:#ccd6f6;">🛠️ Tech Stack</h3>
        <p style="color:#8892b0;">Python · scikit-learn · Streamlit · Plotly · pandas · NumPy · joblib</p>
    </div>
    """, unsafe_allow_html=True)
