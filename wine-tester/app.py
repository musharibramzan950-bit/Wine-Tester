"""
Wine Tester — Flask Backend
Trains model on startup if needed (no pre-built pkl required)
"""

from flask import Flask, render_template, request, jsonify
import json, numpy as np
from pathlib import Path

app = Flask(__name__, template_folder="templates", static_folder="static")
BASE = Path(__file__).parent

FEATURES = ["fixed_acidity","volatile_acidity","citric_acid","residual_sugar",
            "chlorides","free_sulfur_dioxide","total_sulfur_dioxide","density",
            "pH","sulphates","alcohol"]

def train_model():
    print("⏳ Training model (first run ~10 sec)...")
    import numpy as np, pandas as pd, joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score

    np.random.seed(42)
    rows = []
    for _ in range(1200):
        r = np.random.random()
        if r < 0.35:
            fa,va,ca,rs,cl,fso2,tso2,den,ph,sul,alc = (np.random.normal(7.5,1.5),np.random.normal(0.65,0.15),np.random.normal(0.25,0.1),np.random.normal(5.0,2.0),np.random.normal(0.065,0.02),np.random.normal(25,8),np.random.normal(115,30),np.random.normal(0.997,0.002),np.random.normal(3.45,0.15),np.random.normal(0.52,0.1),np.random.normal(9.8,0.8))
            q = np.random.choice([3,4,5],p=[0.05,0.25,0.70])
        elif r < 0.65:
            fa,va,ca,rs,cl,fso2,tso2,den,ph,sul,alc = (np.random.normal(7.2,1.0),np.random.normal(0.38,0.08),np.random.normal(0.38,0.08),np.random.normal(2.8,0.8),np.random.normal(0.045,0.01),np.random.normal(18,5),np.random.normal(85,20),np.random.normal(0.994,0.001),np.random.normal(3.28,0.1),np.random.normal(0.72,0.1),np.random.normal(11.8,0.8))
            q = np.random.choice([7,8,9],p=[0.60,0.35,0.05])
        else:
            fa,va,ca,rs,cl,fso2,tso2,den,ph,sul,alc = (np.random.normal(7.8,1.2),np.random.normal(0.52,0.1),np.random.normal(0.31,0.09),np.random.normal(3.5,1.2),np.random.normal(0.055,0.015),np.random.normal(22,7),np.random.normal(100,25),np.random.normal(0.996,0.002),np.random.normal(3.35,0.12),np.random.normal(0.62,0.1),np.random.normal(10.8,0.9))
            q = 6
        rows.append([round(np.clip(fa,4,15),2),round(np.clip(va,0.1,1.5),3),round(np.clip(ca,0,1),2),round(np.clip(rs,1,15),1),round(np.clip(cl,0.01,0.2),3),round(np.clip(fso2,1,72),1),round(np.clip(tso2,6,289),1),round(np.clip(den,0.990,1.004),4),round(np.clip(ph,2.8,4),2),round(np.clip(sul,0.2,2),2),round(np.clip(alc,8,15),1),q])

    df = pd.DataFrame(rows, columns=FEATURES+["quality"])
    X, y = df[FEATURES].values, df["quality"].values
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    sc = StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)
    mdl = RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=-1)
    mdl.fit(Xtr_s,ytr)
    acc = accuracy_score(yte,mdl.predict(Xte_s))
    cv  = cross_val_score(mdl,sc.transform(X),y,cv=5).mean()
    (BASE/"model").mkdir(exist_ok=True)
    joblib.dump(mdl, BASE/"model/model.pkl"); joblib.dump(sc, BASE/"model/scaler.pkl")
    uv,uc = np.unique(y,return_counts=True)
    stats = {"accuracy":round(float(acc),4),"cv_accuracy":round(float(cv),4),"n_estimators":200,"training_samples":int(len(Xtr)),"feature_importances":dict(zip(FEATURES,mdl.feature_importances_.tolist())),"quality_distribution":{int(k):int(v) for k,v in zip(uv,uc)}}
    with open(BASE/"model/stats.json","w") as f: json.dump(stats,f,indent=2)
    print(f"✅ Done! Accuracy:{acc:.3f} CV:{cv:.3f}")
    return mdl,sc,stats

def load_or_train():
    import joblib
    pkl = BASE/"model/model.pkl"
    try:
        if pkl.exists():
            mdl=joblib.load(pkl); sc=joblib.load(BASE/"model/scaler.pkl")
            with open(BASE/"model/stats.json") as f: stats=json.load(f)
            print("✅ Model loaded."); return mdl,sc,stats
    except Exception as e:
        print(f"⚠️  Load failed ({e}) — deleting and retraining...")
        for p in [BASE/"model/model.pkl", BASE/"model/scaler.pkl"]:
            if p.exists(): p.unlink()
    return train_model()

model,scaler,STATS = load_or_train()

def predict_wine(values):
    arr_s = scaler.transform(np.array(values).reshape(1,-1))
    q = int(model.predict(arr_s)[0])
    probs = model.predict_proba(arr_s)[0]
    prob_map = {int(c):round(float(p)*100,1) for c,p in zip(model.classes_,probs)}
    grade = {3:"Poor",4:"Poor",5:"Average",6:"Good",7:"Very Good",8:"Excellent",9:"Excellent"}.get(q,"Good")
    return {"quality":q,"grade":grade,"confidence":round(float(max(probs))*100,1),"prob_map":prob_map}

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    try: return jsonify({"ok":True,**predict_wine([float(data[f]) for f in FEATURES])})
    except Exception as e: return jsonify({"ok":False,"error":str(e)}),400

@app.route("/api/stats")
def api_stats(): return jsonify(STATS)

if __name__ == "__main__":
    print("🍷 Wine Tester → http://127.0.0.1:5000")
    app.run(debug=False,port=5000)
