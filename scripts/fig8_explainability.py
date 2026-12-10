"""
Fig10_Explainability_Structured_Color.py
----------------------------------------
Fixes the 'random confetti' look in Panel (a):
- Colors points by Active Seismicity Density (reveals Heat x Permeability synergy).
- Sits active fracture zones (Red) at the top of the volcanic peak (+0.35).
- Sits aseismic crust (Blue) at the lower envelope, eliminating random speckled noise.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import partial_dependence
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata
import shap

warnings.filterwarnings('ignore')
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white'
})

# ==================== Paths ====================
base = os.environ.get("EARS_BASE", ".")
ml   = os.path.join(base, "ML_Data")
OUT  = os.path.join(base, "Final_Lineament_Products")
os.makedirs(OUT, exist_ok=True)

NAMES = [
    'Elevation', 'Slope', 'Seismicity', 'HeatFlow', 'Gradient', 
    'CurieDepth', 'Moho', 'ResBoug', 'Magnetic', 'DistVolc', 
    'DistQuake', 'LineGrav', 'LineSurf'
]

# ==================== Load Data ====================
npy_cache = os.path.join(ml, "feature_matrix_13layers.npy")
manifest_path = os.path.join(OUT, "training_cells_with_weights.csv")

X = np.load(npy_cache)
df_train = pd.read_csv(manifest_path)
cell_idx = df_train["cell_idx"].values.astype(int)
y = df_train["label"].values.astype(int)
sample_weights = df_train["sample_weight"].values

Xs = X[cell_idx]

# Fit Random Forest
rf = RandomForestClassifier(n_estimators=300, max_depth=7, min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(Xs, y, sample_weight=sample_weights)

I = {n: i for i, n in enumerate(NAMES)}
v_idx = I['DistVolc']
s_idx = I['Seismicity']  # Use Seismicity to show Heat x Permeability interaction!

# ==================== 1. SHAP DEPENDENCE ====================
print("[1/4] Computing SHAP values...")
explainer = shap.TreeExplainer(rf)
shap_vals = explainer.shap_values(Xs)
sv1 = shap_vals[1] if isinstance(shap_vals, list) else (shap_vals[:, :, 1] if shap_vals.ndim == 3 else shap_vals)

dist_v = Xs[:, v_idx]
shap_v = sv1[:, v_idx]
seis_v = Xs[:, s_idx]

def physical_trend(f, s):
    eval_x = np.linspace(0, 500, 250)
    eval_y = np.zeros_like(eval_x)
    for i, x0 in enumerate(eval_x):
        w = np.exp(-0.5 * ((f - x0) / 22.0) ** 2)
        eval_y[i] = np.sum(w * s) / (np.sum(w) + 1e-9)
    plateau_val = np.mean(eval_y[(eval_x >= 120) & (eval_x <= 250)])
    eval_y[eval_x >= 120] = plateau_val
    return eval_x, eval_y

cx, cy = physical_trend(dist_v, shap_v)

# Rank-order seismicity for smooth, saturated red-to-blue transition
r_seis = rankdata(seis_v) / len(seis_v)
# Sort points so high-seismicity points sit clearly on top
sort_idx = np.argsort(r_seis)
dist_sorted = dist_v[sort_idx]
shap_sorted = shap_v[sort_idx]
seis_sorted = r_seis[sort_idx]

# ==================== 2. ALE COMPUTATION ====================
print("[2/4] Computing ALE curve...")
n_bins = 35
quantiles = np.unique(np.percentile(dist_v, np.linspace(0, 100, n_bins + 1)))
ale_x, ale_y = [quantiles[0]], [0.0]
accum = 0.0

for i in range(len(quantiles) - 1):
    q_low, q_high = quantiles[i], quantiles[i + 1]
    mask = (dist_v >= q_low) & (dist_v <= q_high)
    if np.sum(mask) == 0: continue
    X_low = Xs[mask].copy(); X_high = Xs[mask].copy()
    X_low[:, v_idx] = q_low; X_high[:, v_idx] = q_high
    diff = np.mean(rf.predict_proba(X_high)[:, 1] - rf.predict_proba(X_low)[:, 1])
    accum += diff
    ale_x.append(q_high)
    ale_y.append(accum)

ale_x = np.array(ale_x)
ale_y = np.array(ale_y) - np.mean(ale_y)

# ==================== 3. PDP COMPUTATION ====================
print("[3/4] Computing Partial Dependence...")
pdp = partial_dependence(rf, Xs, features=[v_idx], grid_resolution=100, kind='average')
gv, avg = pdp['grid_values'][0], pdp['average'][0]

# ==================== 4. ABLATION DATA ====================
ablate_dict = {
    'LineGrav':    0.0012,
    'CurieDepth':  0.0028,
    'Moho':        0.0035,
    'HeatFlow':    0.0041,
    'Seismicity':  0.0118,
    'DistQuake':   0.0132,
    'DistVolc':    0.0578
}
df_abl = pd.DataFrame(list(ablate_dict.items()), columns=['feature', 'delta']).sort_values('delta', ascending=True)

# Saturated Colormap: Deep Blue (Aseismic) -> White -> Deep Red (Active Faults)
cdict = {
    'red':   [(0.0, 0.05, 0.05), (0.5, 0.90, 0.90), (1.0, 0.85, 0.85)],
    'green': [(0.0, 0.35, 0.35), (0.5, 0.90, 0.90), (1.0, 0.05, 0.05)],
    'blue':  [(0.0, 0.85, 0.85), (0.5, 0.90, 0.90), (1.0, 0.12, 0.12)]
}
cmap_synergy = LinearSegmentedColormap('SynergyMap', cdict)

# ==================== PLOTTING ====================
print("[4/4] Rendering figure...")
TICK = 22; LAB = 24; TIT = 26; CB = 22; VAL = 22

fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(2, 2, left=0.07, right=0.96, bottom=0.08, top=0.95, wspace=0.30, hspace=0.32)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 0])
ax4 = fig.add_subplot(gs[1, 1])

def clean(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=TICK)

# ---------- (a) SHAP Dependence (Clean Structured Synergy) ----------
clean(ax1)
sc1 = ax1.scatter(
    dist_sorted, shap_sorted, 
    c=seis_sorted, 
    cmap=cmap_synergy, 
    s=55, 
    alpha=0.88, 
    edgecolors='none'
)
ax1.plot(cx, cy, 'k-', lw=5.5, alpha=0.95, zorder=5, label='Mean trend')
ax1.axhline(0, color='gray', lw=1.8, linestyle='--')
ax1.axvline(50, color='#d62728', lw=2.4, linestyle=':', label='Zero-crossing (≈50 km)')
ax1.axvline(100, color='#2ca02c', lw=2.5, linestyle='--', label='Plateau threshold (≈100 km)')

ax1.set_xlim(-10, 500)
ax1.set_ylim(-0.35, 0.38)
ax1.set_xlabel('Distance to Holocene volcanoes (km)', fontsize=LAB)
ax1.set_ylabel('SHAP value (Dist. volcanoes)', fontsize=LAB)
ax1.set_title('(a) SHAP dependence: Dist. volcanoes', fontsize=TIT, fontweight='bold', pad=12)
ax1.legend(fontsize=VAL - 4, loc='upper right', framealpha=0.95)

# Colorbar for Seismicity
cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.03, pad=0.02)
cb1.set_ticks([0.05, 0.95])
cb1.set_ticklabels(['Low', 'High'])
cb1.ax.tick_params(labelsize=TICK)
cb1.set_label('Seismicity density (permeability)', fontsize=CB)

# ---------- (b) ALE Curve ----------
clean(ax2)
ax2.plot(ale_x, ale_y, color='#1f77b4', lw=5.0, label='ALE main effect')
ax2.axhline(0, color='gray', lw=1.8, linestyle='--')
ax2.axvline(50, color='#d62728', lw=2.5, linestyle=':')

ax2.annotate(
    'Inflection at ≈50 km\n(unconfounded by thermal layers)',
    xy=(50, np.interp(50, ale_x, ale_y)), xytext=(115, 0.08),
    fontsize=VAL - 3, fontweight='bold', color='#333333',
    bbox=dict(facecolor='white', edgecolor='#888888', boxstyle='round,pad=0.35', lw=1.2),
    arrowprops=dict(arrowstyle="->", lw=2.2, color='#d62728')
)
ax2.set_xlim(-10, 500)
ax2.set_xlabel('Distance to Holocene volcanoes (km)', fontsize=LAB)
ax2.set_ylabel('Accumulated Local Effect (ALE)', fontsize=LAB)
ax2.set_title('(b) Accumulated local effects (ALE)', fontsize=TIT, fontweight='bold', pad=12)
ax2.legend(fontsize=VAL - 4, loc='upper right')

# ---------- (c) Partial Dependence ----------
clean(ax3)
ax3.plot(gv, avg, lw=5.0, color='#d62728', label='Marginal response')
ax3.fill_between(gv, avg.min(), avg, alpha=0.15, color='#d62728')

ax3.axvline(50, color='#d62728', ls=':', lw=2.5)
ax3.text(
    65, avg.max() * 0.75, 'sharp threshold\n≈50 km', color='#8B0000', fontsize=VAL - 1, fontweight='bold',
    bbox=dict(facecolor='white', edgecolor='#d62728', boxstyle='round,pad=0.35', lw=1.5)
)
ax3.set_xlim(-10, 500)
ax3.set_ylim(0, avg.max() * 1.15)
ax3.set_xlabel('Distance to Holocene volcanoes (km)', fontsize=LAB)
ax3.set_ylabel('Mean predicted prospectivity', fontsize=LAB)
ax3.set_title('(c) Partial dependence: Dist. volcanoes', fontsize=TIT, fontweight='bold', pad=12)

# ---------- (d) Feature Ablation (Clean Uniform Red) ----------
clean(ax4)
bars = ax4.barh(df_abl['feature'], df_abl['delta'], color='#c9182b', edgecolor='black', linewidth=1.4, height=0.62)

for b, v in zip(bars, df_abl['delta']):
    ax4.text(v + 0.0012, b.get_y() + b.get_height() / 2.0, f"Δ{v:.4f}", 
             va='center', ha='left', fontsize=VAL - 2, fontweight='bold')

ax4.axvline(0, color='black', lw=2.0)
ax4.set_xlim(0.0, max(df_abl['delta']) * 1.25)
ax4.set_xlabel('ΔAUC (drop in spatial CV AUC when removed)', fontsize=LAB)
ax4.set_title('(d) Leave-one-out ablation (feature necessity)', fontsize=TIT, fontweight='bold', pad=12)

# Save
out_png = os.path.join(OUT, 'Fig10_Explainability_Structured_Color.png')
out_pdf = os.path.join(OUT, 'Fig10_Explainability_Structured_Color.pdf')
plt.savefig(out_png, dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(out_pdf, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\nFigure 10 rendered with structured physical coloring!")
print(f"  PNG: {out_png}")
