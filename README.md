# 🍷 Wine Tester — ML Portfolio Project

> **"The better the data, the better the result."**

A full end-to-end Machine Learning web app that predicts wine quality in real time based on 11 physicochemical features. Built with Python, scikit-learn, and Flask.

---

## 📸 Screenshots

| Hero | Wine Tester |
|------|-------------|
| ![Hero](screenshots/01_hero.png) | ![Tester](screenshots/02_tester_top.png) |

| Dashboard | Contact |
|-----------|---------|
| ![Dashboard](screenshots/04_dashboard_top.png) | ![Contact](screenshots/08_contact.png) |

---

## 🚀 Quick Start

### Step 1 — Install dependencies
```bash
pip install flask scikit-learn numpy pandas joblib
```

### Step 2 — Run
```bash
python app.py
```

### Step 3 — Open browser
```
http://127.0.0.1:5000
```

> ⏳ First launch trains the model (~10 sec). Subsequent runs load instantly.

---

## 📁 Project Structure

```
wine-tester/
├── app.py                  ← Flask server + auto-train
├── requirements.txt
├── run.bat / run.sh        ← One-click launchers
├── README.md
├── model/
│   ├── train.py            ← Standalone training script
│   ├── model.pkl           ← Auto-generated on first run
│   ├── scaler.pkl
│   └── stats.json
├── data/
│   └── wine_data.csv       ← 1,200 synthetic samples
├── templates/
│   └── index.html          ← Single-page app
├── static/
│   ├── css/main.css
│   └── js/main.js
└── screenshots/            ← 9 app screenshots
```

---

## 🧠 ML Pipeline

| Step | Detail |
|------|--------|
| Data | 1,200 synthetic wine samples, realistic distributions |
| Split | 80/20 train-test, stratified |
| Model | Random Forest — 200 trees, max depth 12 |
| Scaler | StandardScaler |
| Eval | 5-fold CV ~67% accuracy |
| Deploy | joblib → Flask REST API |

---

## 🖥️ Pages

**Tester** — 11 sliders → real-time prediction with animated quality ring  
**Dashboard** — accuracy stats, feature importance, charts (line, radar, gauges)  
**Contact** — Gmail, LinkedIn, GitHub, Instagram, Linktree  

---

## 🛠️ Tech Stack

Python · scikit-learn · Flask · NumPy · Pandas · joblib · Chart.js · Vanilla JS

---

## 👤 Musharib Ramzan

- 📧 musharibramzan950@gmail.com
- 💼 https://www.linkedin.com/in/musharib-ramzan-6609a739b
- 🐙 https://github.com/musharibramzan950-bit
- 📸 https://www.instagram.com/___musharib____
- 🌿 https://linktr.ee/Musharib_
