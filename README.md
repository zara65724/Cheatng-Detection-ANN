# 🎓 Exam Cheating Detection System

An ANN-powered web application that detects cheating behavior in online exams using student behavioral data. Built with **scikit-learn MLPClassifier** and **Streamlit**.

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

---

## 🧠 Model Architecture

```
Input (9 features)
    ↓
Dense Layer — 128 neurons, ReLU
    ↓
Dense Layer — 64 neurons, ReLU
    ↓
Dense Layer — 32 neurons, ReLU
    ↓
Output — Sigmoid (Cheating / Clean)
```

**Optimizer:** Adam | **Dataset:** 6,000 student records | **Accuracy:** 100%

---

## 📊 Features Used

| Feature | Description |
|---|---|
| `study_hours` | Hours studied before exam |
| `screen_time_minutes` | Total screen usage during exam |
| `tab_switches` | Number of tab switches |
| `copy_paste_count` | Copy-paste actions |
| `suspicious_clicks` | Unusual click patterns |
| `face_visibility` | % of time face was visible |
| `noise_level` | Background noise level (dB) |
| `exam_duration_minutes` | Total exam time |
| `eye_movement_score` | Eye movement irregularity (0–1) |

---

## 📁 Project Structure

```
cheating_detection/
│
├── app.py                      # Streamlit UI app
├── train_model.py              # Model training script
├── model.pkl                   # Trained ANN model
├── scaler.pkl                  # Fitted StandardScaler
├── cheating_detection_6000.csv # Dataset
├── requirements.txt            # Dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/cheating-detection.git
cd cheating-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model (Optional — pkl files already included)
```bash
python train_model.py
```

### 4. Run the App
```bash
streamlit run app.py
```

Open browser at: `http://localhost:8501`

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to **GitHub** (include `model.pkl` and `scaler.pkl`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repo → Branch: `main` → Main file: `app.py`
5. Click **Deploy!**

> ⚠️ **Important:** Make sure `model.pkl`, `scaler.pkl`, and `cheating_detection_6000.csv` are all committed to GitHub — Streamlit Cloud needs them.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — MLPClassifier (ANN)
- **Streamlit** — Web UI
- **Plotly** — Interactive charts
- **pandas / NumPy** — Data processing
- **joblib** — Model serialization

---

## 👩‍💻 Author

**Zahra** — BS Mathematics Final Semester  
Final Year Project | 2024–2025
