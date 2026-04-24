"""
train_model.py — Train ANN and save model + scaler
Run: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ── Features ────────────────────────────────────────────────────────────────
FEATURES = [
    'study_hours', 'screen_time_minutes', 'tab_switches', 'copy_paste_count',
    'suspicious_clicks', 'face_visibility', 'noise_level',
    'exam_duration_minutes', 'eye_movement_score'
]

# ── Task 1: Load & Explore ───────────────────────────────────────────────────
print("=" * 55)
print("  ANN Exam Cheating Detection — Model Training")
print("=" * 55)

df = pd.read_csv("cheating_detection_6000.csv")
print(f"\n[Task 1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
print(df.head(3))
print("\nLabel Distribution:")
print(df['cheating_label'].value_counts())

# ── Task 3: Preprocess ──────────────────────────────────────────────────────
X = df[FEATURES]
y = df['cheating_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"\n[Task 3] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── Task 4 & 5: Build & Train ANN ───────────────────────────────────────────
model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=300,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
print("\n[Task 4-5] Training ANN...")
model.fit(X_train_sc, y_train)
print("Training complete!")

# ── Task 6: Evaluate ────────────────────────────────────────────────────────
y_pred = model.predict(X_test_sc)
acc = accuracy_score(y_test, y_pred)
print(f"\n[Task 6] Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Clean', 'Cheating']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ── Task 7: Detection Function ──────────────────────────────────────────────
def detect_cheating(study_hours, screen_time_minutes, tab_switches,
                    copy_paste_count, suspicious_clicks, face_visibility,
                    noise_level, exam_duration_minutes, eye_movement_score):
    """
    Predict whether a student is cheating based on behavioral features.
    Returns: (prediction: int, probability: float)
             prediction = 1 (Cheating) or 0 (Clean)
    """
    data = np.array([[study_hours, screen_time_minutes, tab_switches,
                      copy_paste_count, suspicious_clicks, face_visibility,
                      noise_level, exam_duration_minutes, eye_movement_score]])
    data_scaled = scaler.transform(data)
    prediction  = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1]
    return int(prediction), float(probability)

# Quick test
pred, prob = detect_cheating(2.0, 200, 20, 15, 12, 40, 75, 120, 0.95)
label = "CHEATING" if pred == 1 else "CLEAN"
print(f"\n[Task 7] Sample test → {label} (Risk: {prob*100:.1f}%)")

# ── Task 8: Save Model & Scaler ─────────────────────────────────────────────
joblib.dump(model,  "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n[Task 8] model.pkl and scaler.pkl saved ✓")
print("\nAll tasks complete! Run the app with: streamlit run app.py")
