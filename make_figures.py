"""
Make every chart used in Chapter 4 from the dataset and the trained models.

    Figure 4.2  Number of samples per crop                 (dataset)
    Figure 4.3  Pearson correlation between the 7 features (dataset)
    Figure 4.4  Boxplots of the 7 features                 (dataset)
    Figure 4.5  Average feature values for each crop       (dataset)
    Figure 4.6  Test accuracy of all nine models           (models/metrics.json)
    Figure 4.7  Confusion matrix of the champion           (models/metrics.json)
    Figure 4.8  Global SHAP feature importance             (models/shap_explainer.joblib)

Figures 4.1 (workflow diagram) and 4.9 to 4.12 (screenshots of the web app) are not charts,
so they are not made here.

Run (after train_model.py):
    python make_figures.py
Output: results/figures/figure_4_2.png ... figure_4_8.png
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
F = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABEL = {"N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)", "temperature": "Temperature (°C)",
         "humidity": "Humidity (%)", "ph": "Soil pH", "rainfall": "Rainfall (mm)"}
BLUE, GREY = "#2878d8", "#c2c1b4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv").drop_duplicates().dropna().reset_index(drop=True)
metrics = json.load(open(ROOT / "models" / "metrics.json"))


def save(fig, n):
    fig.tight_layout()
    fig.savefig(OUT / f"figure_4_{n}.png", dpi=300, facecolor="white")
    plt.close(fig)


# Figure 4.2: samples per crop
counts = df["label"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6.3, 5.6))
ax.barh([c.capitalize() for c in counts.index[::-1]], counts.values[::-1], color=BLUE)
for y, v in enumerate(counts.values[::-1]):
    ax.text(v + 1, y, str(v), va="center", fontsize=8)
ax.set_xlabel("Number of samples"); ax.set_xlim(0, 120)
save(fig, 2)

# Figure 4.3: Pearson correlation (lower triangle)
corr = df[F].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(6.0, 4.6))
shown = corr.where(~mask)
im = ax.imshow(shown.values[1:, :-1], cmap="coolwarm", vmin=-1, vmax=1)
for i in range(1, 7):
    for j in range(0, i):
        ax.text(j, i - 1, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_xticks(range(6)); ax.set_xticklabels([LABEL[f] for f in F[:-1]], rotation=35, ha="right")
ax.set_yticks(range(6)); ax.set_yticklabels([LABEL[f] for f in F[1:]])
fig.colorbar(im, ax=ax, label="Pearson correlation")
save(fig, 3)

# Figure 4.4: boxplots
fig, axes = plt.subplots(1, 7, figsize=(7.0, 3.4))
for ax, f in zip(axes, F):
    ax.boxplot(df[f], widths=0.6, patch_artist=True, boxprops=dict(facecolor="#cfe0f6", color=BLUE),
               medianprops=dict(color=BLUE), flierprops=dict(marker="o", markersize=2, markerfacecolor="#d9534f", markeredgecolor="#d9534f"))
    ax.set_title(LABEL[f].replace(" (", "\n("), fontsize=9); ax.set_xticks([])
save(fig, 4)

# Figure 4.5: average feature values per crop, coloured by standardised mean
means = df.groupby("label")[F].mean()
z = (means - df[F].mean()) / df[F].std()
fig, ax = plt.subplots(figsize=(6.3, 7.4))
im = ax.imshow(z.values, cmap="coolwarm", vmin=-3, vmax=3, aspect="auto")
for i in range(len(means)):
    for j, f in enumerate(F):
        v = means.values[i, j]
        ax.text(j, i, f"{v:.1f}" if f in ("ph",) else f"{v:.0f}", ha="center", va="center", fontsize=7)
ax.set_yticks(range(len(means))); ax.set_yticklabels([c.capitalize() for c in means.index])
ax.set_xticks(range(7)); ax.set_xticklabels([LABEL[f] for f in F], rotation=35, ha="right")
fig.colorbar(im, ax=ax, label="Above or below the average of all crops (standard deviations)")
save(fig, 5)

# Figure 4.6: test accuracy of the nine models
m = metrics["models"]; champ = metrics["champion"]
order = sorted(m, key=lambda n: (-m[n]["accuracy"], -m[n]["cv_mean"]))[::-1]
acc = [m[n]["accuracy"] * 100 for n in order]
fig, ax = plt.subplots(figsize=(6.3, 3.9))
ax.barh(order, acc, color=[BLUE if n == champ else GREY for n in order], height=0.68)
for y, v in enumerate(acc):
    ax.text(v + 0.05, y, f"{v:.2f}%", va="center", fontsize=8.5)
ax.set_xlim(96, 100.4); ax.set_xlabel("Test accuracy (%)")
ax.grid(axis="x", color="#e0e0e0"); ax.set_axisbelow(True)
save(fig, 6)

# Figure 4.7: confusion matrix of the champion
cm = np.array(metrics["confusion_matrix"]); names = [c.capitalize() for c in metrics["class_names"]]
fig, ax = plt.subplots(figsize=(6.6, 6.0))
ax.imshow(cm, cmap="Blues")
for i in range(len(cm)):
    for j in range(len(cm)):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 10 else "black")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7.5)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
ax.set_xlabel("Predicted crop"); ax.set_ylabel("True crop")
save(fig, 7)

# Figure 4.8: global SHAP importance (Random Forest proxy, 200 test samples, all 22 classes)
y = df["label"].to_numpy(dtype=str)
_, X_te, _, _ = train_test_split(df[F].values, y, test_size=0.20, stratify=y, random_state=42)
scaler = joblib.load(ROOT / "models" / "scaler.joblib")
fusion = joblib.load(ROOT / "models" / "fusion_pipeline.joblib")
explainer = joblib.load(ROOT / "models" / "shap_explainer.joblib")
X_f = fusion.transform(scaler.transform(X_te))
rng = np.random.default_rng(42)
sample = X_f[rng.choice(len(X_f), size=200, replace=False)]
sv = explainer.shap_values(sample)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # (samples, features, classes)
imp = np.abs(sv).mean(axis=(0, 2))
names = fusion.fused_feature_names
top = np.argsort(imp)[::-1][:10][::-1]
fig, ax = plt.subplots(figsize=(6.3, 3.9))
ax.barh([names[i] for i in top], imp[top], color=BLUE)
ax.set_xlabel("Mean absolute SHAP value (all 22 classes)")
save(fig, 8)
json.dump({names[i]: float(imp[i]) for i in np.argsort(imp)[::-1]}, open(OUT / "figure_4_8_values.json", "w"), indent=1)

print("saved to", OUT)
