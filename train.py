"""Latih model Random Forest dan simpan ke model_rf.joblib.

Pemakaian (di terminal VS Code):
    python train.py                       # pakai data/train.csv.gz
    python train.py --data lokasi/train.csv.gz
    python train.py --fast                # tuning singkat untuk uji coba
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CAT_COLS, NUM_COLS, TARGET, build_features

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train.csv.gz")
ap.add_argument("--fast", action="store_true")
args = ap.parse_args()

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

if not Path(args.data).exists():
    raise SystemExit(f"File {args.data} tidak ditemukan. Download train.csv.gz dari Kaggle "
                     "lalu taruh di folder data/.")

df = pd.read_csv(args.data)
print("Data:", df.shape)
X, y = build_features(df), df[TARGET]

# --- EDA singkat (gambar disimpan ke outputs/)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
df[TARGET].value_counts().plot.bar(ax=ax[0], color="#1F5F5B", title="Distribusi OutcomeType")
pd.crosstab(df["AnimalType"], df[TARGET], normalize="index").plot.bar(
    stacked=True, ax=ax[1], title="Proporsi outcome per jenis hewan")
plt.tight_layout(); plt.savefig(OUT / "eda_outcome.png", dpi=150); plt.close()

# --- split & pipeline
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CAT_COLS),
    ("num", SimpleImputer(strategy="median"), NUM_COLS),
])

baseline = Pipeline([("pre", pre), ("rf", RandomForestClassifier(
    n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=42))])
baseline.fit(X_train, y_train)
bp = baseline.predict(X_test)
print(f"Baseline  acc={accuracy_score(y_test, bp):.4f}  macroF1={f1_score(y_test, bp, average='macro'):.4f}")

# --- tuning
param_dist = {
    "rf__n_estimators": [100, 200, 300],
    "rf__max_depth": [10, 15, 20, 30, None],
    "rf__min_samples_leaf": [1, 2, 4, 8],
    "rf__min_samples_split": [2, 5, 10],
    "rf__max_features": ["sqrt", "log2", 0.3],
}
search = RandomizedSearchCV(
    Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        class_weight="balanced_subsample", n_jobs=-1, random_state=42))]),
    param_dist, n_iter=3 if args.fast else 12, cv=2 if args.fast else 3,
    scoring="f1_macro", n_jobs=-1, random_state=42, verbose=1)
search.fit(X_train, y_train)
best = search.best_estimator_
print("Best params:", search.best_params_)

# --- evaluasi
pred = best.predict(X_test)
acc, mf1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
print(f"\nFinal     acc={acc:.4f}  macroF1={mf1:.4f}\n")
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
print(classification_report(y_test, pred, zero_division=0))

labels = best.classes_
cm = confusion_matrix(y_test, pred, labels=labels)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax[0])
ax[0].set_title("Confusion Matrix"); ax[0].set_xlabel("Prediksi"); ax[0].set_ylabel("Aktual")
sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax[1])
ax[1].set_title("Dinormalisasi per kelas aktual"); ax[1].set_xlabel("Prediksi")
plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

# --- feature importance (digabung per fitur asal)
names = best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(best.named_steps["rf"].feature_importances_, index=names)

def origin(n):
    base = n.split("__", 1)[1]
    return next((c for c in CAT_COLS if base.startswith(c + "_")), base)

imp = imp.groupby(origin).sum().sort_values(ascending=False)
imp.sort_values().plot.barh(figsize=(8, 5), color="#1F5F5B", title="Feature Importance")
plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()
print(imp.round(4))

# --- simpan
options = {}
for t in ["Dog", "Cat"]:
    sub = X[X["AnimalType"] == t]
    options[t] = {"breeds": sub["BreedMain"].value_counts().head(25).index.tolist(),
                  "colors": sub["ColorMain"].value_counts().head(15).index.tolist()}

bundle = {
    "pipeline": best,
    "options": options,
    "best_params": {k.replace("rf__", ""): v for k, v in search.best_params_.items()},
    "metrics": {"accuracy": float(acc), "macro_f1": float(mf1)},
    "per_class_f1": {c: float(report[c]["f1-score"]) for c in labels},
    "top_importances": {k: float(v) for k, v in imp.head(8).items()},
}
joblib.dump(bundle, "model_rf.joblib", compress=3)
json.dump({"accuracy": acc, "macro_f1": mf1, "best_params": {k: str(v) for k, v in search.best_params_.items()}},
          open(OUT / "metrics.json", "w"), indent=2)
print(f"\nModel tersimpan: model_rf.joblib ({os.path.getsize('model_rf.joblib')/1e6:.1f} MB)")
