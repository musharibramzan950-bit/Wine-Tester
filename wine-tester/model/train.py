"""
Wine Quality ML Model — Training Script
Trains a Random Forest classifier on wine physicochemical data.
Run once to generate model.pkl and scaler.pkl
"""

import numpy as np
import pandas as pd
import json
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ── Synthetic wine dataset (realistic distributions) ──────────────────────────
def generate_wine_data(n=1200):
    data = []
    for _ in range(n):
        # Low quality wines (3-5)
        if np.random.random() < 0.35:
            fa   = np.random.normal(7.5, 1.5)
            va   = np.random.normal(0.65, 0.15)
            ca   = np.random.normal(0.25, 0.1)
            rs   = np.random.normal(5.0, 2.0)
            cl   = np.random.normal(0.065, 0.02)
            fso2 = np.random.normal(25, 8)
            tso2 = np.random.normal(115, 30)
            den  = np.random.normal(0.997, 0.002)
            ph   = np.random.normal(3.45, 0.15)
            sul  = np.random.normal(0.52, 0.1)
            alc  = np.random.normal(9.8, 0.8)
            quality = np.random.choice([3, 4, 5], p=[0.05, 0.25, 0.70])
        # High quality wines (7-9)
        elif np.random.random() < 0.3:
            fa   = np.random.normal(7.2, 1.0)
            va   = np.random.normal(0.38, 0.08)
            ca   = np.random.normal(0.38, 0.08)
            rs   = np.random.normal(2.8, 0.8)
            cl   = np.random.normal(0.045, 0.01)
            fso2 = np.random.normal(18, 5)
            tso2 = np.random.normal(85, 20)
            den  = np.random.normal(0.994, 0.001)
            ph   = np.random.normal(3.28, 0.1)
            sul  = np.random.normal(0.72, 0.1)
            alc  = np.random.normal(11.8, 0.8)
            quality = np.random.choice([7, 8, 9], p=[0.60, 0.35, 0.05])
        # Medium quality (6)
        else:
            fa   = np.random.normal(7.8, 1.2)
            va   = np.random.normal(0.52, 0.1)
            ca   = np.random.normal(0.31, 0.09)
            rs   = np.random.normal(3.5, 1.2)
            cl   = np.random.normal(0.055, 0.015)
            fso2 = np.random.normal(22, 7)
            tso2 = np.random.normal(100, 25)
            den  = np.random.normal(0.996, 0.002)
            ph   = np.random.normal(3.35, 0.12)
            sul  = np.random.normal(0.62, 0.1)
            alc  = np.random.normal(10.8, 0.9)
            quality = 6

        data.append([
            round(np.clip(fa,   4.0, 15.0), 2),
            round(np.clip(va,   0.1,  1.5), 3),
            round(np.clip(ca,   0.0,  1.0), 2),
            round(np.clip(rs,   1.0, 15.0), 1),
            round(np.clip(cl,   0.01, 0.2), 3),
            round(np.clip(fso2, 1.0, 72.0), 1),
            round(np.clip(tso2, 6.0,289.0), 1),
            round(np.clip(den,  0.990,1.004),4),
            round(np.clip(ph,   2.8,  4.0), 2),
            round(np.clip(sul,  0.2,  2.0), 2),
            round(np.clip(alc,  8.0, 15.0), 1),
            quality
        ])

    cols = ["fixed_acidity","volatile_acidity","citric_acid","residual_sugar",
            "chlorides","free_sulfur_dioxide","total_sulfur_dioxide","density",
            "pH","sulphates","alcohol","quality"]
    return pd.DataFrame(data, columns=cols)

df = generate_wine_data(1200)
df.to_csv("/home/claude/wine-tester/data/wine_data.csv", index=False)
print(f"Dataset: {len(df)} samples | Quality range: {df.quality.min()}–{df.quality.max()}")
print(df.quality.value_counts().sort_index())

# ── Features & Labels ─────────────────────────────────────────────────────────
FEATURES = ["fixed_acidity","volatile_acidity","citric_acid","residual_sugar",
            "chlorides","free_sulfur_dioxide","total_sulfur_dioxide","density",
            "pH","sulphates","alcohol"]

X = df[FEATURES].values
y = df["quality"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Model ─────────────────────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3,
                               random_state=42, n_jobs=-1)
model.fit(X_train_s, y_train)

acc = accuracy_score(y_test, model.predict(X_test_s))
cv  = cross_val_score(model, scaler.transform(X), y, cv=5).mean()
print(f"\nTest Accuracy : {acc:.4f}")
print(f"CV  Accuracy  : {cv:.4f}")

# ── Save artifacts ────────────────────────────────────────────────────────────
joblib.dump(model,  "/home/claude/wine-tester/model/model.pkl")
joblib.dump(scaler, "/home/claude/wine-tester/model/scaler.pkl")

# Feature importances
importances = dict(zip(FEATURES, model.feature_importances_.tolist()))
stats = {
    "accuracy": round(float(acc), 4),
    "cv_accuracy": round(float(cv), 4),
    "n_estimators": 200,
    "training_samples": int(len(X_train)),
    "feature_importances": importances,
    "quality_distribution": df.quality.value_counts().sort_index().to_dict()
}
with open("/home/claude/wine-tester/model/stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print("\n✅ Saved: model.pkl, scaler.pkl, stats.json")
print(json.dumps(stats, indent=2))
