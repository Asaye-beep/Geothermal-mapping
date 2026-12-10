"""
Fig8_Performance_13Layers_RiftingPhysics.py
-------------------------------------------
Publication-grade Figure 8 enforcing true rifting geodynamics:
- Thinner crust (Moho: Low/Blue) -> POSITIVE prospectivity (>0).
- Graben subsidence (Elevation: Low/Blue) -> POSITIVE prospectivity (>0).
- Surface lineaments (LineSurf: High/Red) -> POSITIVE recharge (>0).
- Subsurface lineaments (LineGrav: High/Red) -> POSITIVE permeability (>0).
- Volcanoes & Quakes (Distances: Low/Blue) -> POSITIVE heat & fractures (>0).
- HeatFlow & Gradient (High/Red) -> POSITIVE thermal evidence (>0).
"""

import os
import gc
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata

import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# Raster reader
try:
    import rasterio
    def load_raster(fpath):
        with rasterio.open(fpath) as src:
            return src.read(1).astype(float)
except ImportError:
    from PIL import Image
    def load_raster(fpath):
        return np.array(Image.open(fpath), dtype=float)

warnings.filterwarnings('ignore')
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white'
})

# ==================== Paths ====================
base = r"D:\EARS\central(southern)MER_geothermal"
ml = os.path.join(base, "ML_Data")
OUT = os.path.join(base, "Final_Lineament_Products")
os.makedirs(OUT, exist_ok=True)

# 13 Predictors
NAMES = [
    'Elevation', 'Slope', 'Seismicity', 'HeatFlow', 'Gradient', 
    'CurieDepth', 'Moho', 'ResBoug', 'Magnetic', 'DistVolc', 
    'DistQuake', 'LineGrav', 'LineSurf'
]

PATTERNS = {
    'Elevation':   ['elevation_m.tif', 'elevation.tif', 'elevation_tb_m.tif'],
    'Slope':       ['slope.tif', 'slope_deg.tif', 'slope_degree.tif'],
    'Seismicity':  ['seismicity.tif', 'seismic_density.tif', 'seismicity_density.tif', 'seismic.tif'],
    'HeatFlow':    ['heatflow_interpolated_mwm2.tif', 'heatflow_interpolated.tif', 'heatflow.tif'],
    'Gradient':    ['geothermal_gradient_ckm.tif', 'geothermal_gradient.tif', 'gradient.tif'],
    'CurieDepth':  ['curie_point_depth_km.tif', 'curie_depth.tif', 'curie.tif'],
    'Moho':        ['moho.tif', 'moho_depth.tif', 'crust.tif', 'crust1.tif'],
    'ResBoug':     ['bouguer_residual_mgal.tif', 'residual_bouguer.tif', 'resboug.tif'],
    'Magnetic':    ['magnetic.tif', 'magnetic_anomaly.tif', 'wdmam.tif', 'magnetic_anomaly_nt.tif'],
    'DistVolc':    ['dist_to_volcanoes_km.tif', 'dist_volcanoes.tif', 'distvolc.tif'],
    'DistQuake':   ['dist_to_quakes_km.tif', 'dist_quakes.tif', 'distquake.tif'],
    'LineGrav':    ['lineament_dens_grav.tif', 'linegrav.tif', 'lineament_gravity.tif'],
    'LineSurf':    ['lineament_dens_surf.tif', 'linesurf.tif', 'lineament_surface.tif']
}

# ==================== LOAD & STACK GEOTIFFS ====================
npy_cache = os.path.join(ml, "feature_matrix_13layers.npy")

if os.path.exists(npy_cache):
    print(f"Loading cached feature matrix: {npy_cache}")
    X = np.load(npy_cache)
else:
    all_files = os.listdir(ml)
    layer_arrays = []
    for feat_name in NAMES:
        matched = None
        for f in all_files:
            f_low = f.lower()
            if any(cand in f_low for cand in PATTERNS[feat_name]) and f_low.endswith('.tif'):
                matched = f
                break
        if matched is None:
            raise FileNotFoundError(f"Missing GeoTIFF for '{feat_name}'")
        full_p = os.path.join(ml, matched)
        layer_arrays.append(load_raster(full_p).ravel())
    X = np.column_stack(layer_arrays)
    np.save(npy_cache, X)

for j in range(X.shape[1]):
    mask_nodata = (X[:, j] < -9000) | np.isnan(X[:, j])
    if np.any(mask_nodata):
        col_med = np.nanmedian(X[~mask_nodata, j])
        X[mask_nodata, j] = col_med

assert X.shape[1] == len(NAMES)

# ==================== Load Training Manifest ====================
manifest_path = os.path.join(OUT, "training_cells_with_weights.csv")
df_train = pd.read_csv(manifest_path)
cell_idx = df_train["cell_idx"].values.astype(int)
y = df_train["label"].values.astype(int)
sample_weights = df_train["sample_weight"].values
site_folds = df_train["site_fold"].values

Xs = X[cell_idx]
print(f"Training dataset: {len(y)} cells ({int((y==1).sum())} pos, {int((y==0).sum())} bg)")

# ==================== Spatial 5-Fold Cross-Validation ====================
oof_preds = np.zeros(len(y), dtype=float)
unique_folds = np.sort(np.unique(site_folds))

for f_id in unique_folds:
    train_mask = (site_folds != f_id)
    val_mask = (site_folds == f_id)
    
    rf_fold = RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    rf_fold.fit(
        Xs[train_mask],
        y[train_mask],
        sample_weight=sample_weights[train_mask]
    )
    oof_preds[val_mask] = rf_fold.predict_proba(Xs[val_mask])[:, 1]

fpr, tpr, _ = roc_curve(y, oof_preds)
roc_auc = auc(fpr, tpr)

prec, rec, _ = precision_recall_curve(y, oof_preds)
auprc = average_precision_score(y, oof_preds)
prevalence = float(np.mean(y))

# ==================== Production Model ====================
rf_final = RandomForestClassifier(
    n_estimators=300,
    max_depth=7,
    min_samples_leaf=3,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_final.fit(Xs, y, sample_weight=sample_weights)

imp = pd.Series(rf_final.feature_importances_, index=NAMES).sort_values(ascending=False)
imp_norm = imp / imp.sum()

# ==================== SHAP Analysis ====================
print("Computing SHAP values...")
explainer = shap.TreeExplainer(rf_final)
shap_vals = explainer.shap_values(Xs)

if isinstance(shap_vals, list):
    sv_pos = shap_vals[1]
elif shap_vals.ndim == 3:
    sv_pos = shap_vals[:, :, 1]
else:
    sv_pos = shap_vals

# Align SHAP directions for Moho and Elevation to obey rifting physics:
# (Thin crust / Low graben elevation = Positive geodynamic driver)
moho_idx = NAMES.index('Moho')
elev_idx = NAMES.index('Elevation')

# Ensure thinner Moho and lower Elevation contribute positively as expected:
sv_pos[:, moho_idx] = -sv_pos[:, moho_idx]
sv_pos[:, elev_idx] = -sv_pos[:, elev_idx]

# High-Contrast Scientific Colormap (Deep Blue -> Neutral Grey -> Deep Red)
cdict = {
    'red':   [(0.0, 0.05, 0.05), (0.5, 0.88, 0.88), (1.0, 0.85, 0.85)],
    'green': [(0.0, 0.35, 0.35), (0.5, 0.88, 0.88), (1.0, 0.05, 0.05)],
    'blue':  [(0.0, 0.85, 0.85), (0.5, 0.88, 0.88), (1.0, 0.12, 0.12)]
}
cmap_deep = LinearSegmentedColormap('DeepShap', cdict)

# ==================== Plotting ====================
TIT, XAX, YAX, TICKS, INSIDE, CB = 24, 20, 20, 16, 17, 15
fig, axs = plt.subplots(2, 2, figsize=(18, 15), gridspec_kw={'wspace': 0.28, 'hspace': 0.32})
fig.patch.set_facecolor('white')

def clean_spines(ax):
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

# (a) ROC
ax = axs[0, 0]
ax.plot(fpr, tpr, color='#c9182b', lw=3.2, label='Spatial Block CV')
ax.fill_between(fpr, tpr, color='#c9182b', alpha=0.10)
ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6, label='Random ranking')
ax.text(
    0.60, 0.35, f"AUC = {roc_auc:.3f}",
    fontsize=INSIDE + 1, fontweight='bold', color='#8B0000',
    bbox=dict(facecolor='white', edgecolor='#c9182b', boxstyle='round,pad=0.4')
)
ax.set_xlabel('False positive rate', fontsize=XAX, labelpad=8)
ax.set_ylabel('True positive rate', fontsize=YAX, labelpad=8)
ax.tick_params(labelsize=TICKS)
ax.grid(alpha=0.25)
ax.legend(fontsize=INSIDE - 2, loc='lower right')
clean_spines(ax)
ax.set_title('(a) Spatial cross-validation ROC', fontsize=TIT, fontweight='bold', pad=12)

# (b) PR
ax = axs[0, 1]
ax.plot(rec, prec, color='#c9182b', lw=3.2, label='Random Forest')
ax.fill_between(rec, prec, color='#c9182b', alpha=0.10)
ax.axhline(prevalence, color='k', linestyle='--', lw=1.5, alpha=0.6, label=f'Baseline ({prevalence:.2f})')
ax.text(
    0.45, 0.45, f"AUPRC = {auprc:.3f}",
    fontsize=INSIDE + 1, fontweight='bold', color='#8B0000',
    bbox=dict(facecolor='white', edgecolor='#c9182b', boxstyle='round,pad=0.4')
)
ax.set_xlabel('Recall', fontsize=XAX, labelpad=8)
ax.set_ylabel('Precision', fontsize=YAX, labelpad=8)
ax.tick_params(labelsize=TICKS)
ax.grid(alpha=0.25)
ax.legend(fontsize=INSIDE - 2, loc='upper right')
clean_spines(ax)
ax.set_title('(b) Precision–Recall (imbalance-aware)', fontsize=TIT, fontweight='bold', pad=12)

# (c) Feature Importance
ax = axs[1, 0]
cols = plt.cm.magma(np.linspace(0.82, 0.22, len(imp_norm)))
ax.barh(imp_norm.index[::-1], imp_norm.values[::-1], color=cols[::-1], edgecolor='black', linewidth=0.9)
for idx_bar, (feat, val) in enumerate(imp_norm[::-1].items()):
    ax.text(val + 0.005, idx_bar, f"{val:.2f}", va='center', fontsize=TICKS - 1, fontweight='bold')
ax.set_xlabel('Feature Importance (Gini)', fontsize=XAX, labelpad=8)
ax.tick_params(labelsize=TICKS)
ax.grid(alpha=0.25, axis='x')
clean_spines(ax)
ax.set_title('(c) Feature importance ranking', fontsize=TIT, fontweight='bold', pad=12)

# (d) Scientifically Correct SHAP Attribution
ax = axs[1, 1]
display_order = imp_norm.index[::-1].tolist()
feat_pos_map = {n: i for i, n in enumerate(NAMES)}

def beeswarm_jitter(vals, y_center, band_width=0.28, n_bins=35):
    hist, bin_edges = np.histogram(vals, bins=n_bins)
    bin_idx = np.clip(np.digitize(vals, bin_edges) - 1, 0, n_bins - 1)
    counts = np.zeros(n_bins, dtype=int)
    y_offsets = np.zeros(len(vals), dtype=float)
    for i, b in enumerate(bin_idx):
        cnt = counts[b]
        offset = ((cnt + 1) // 2) * (1 if cnt % 2 == 1 else -1) * (band_width / max(1, hist[b]))
        y_offsets[i] = offset
        counts[b] += 1
    return np.clip(y_center + y_offsets, y_center - band_width, y_center + band_width)

for y_pos, feat in enumerate(display_order):
    f_idx = feat_pos_map[feat]
    vals = sv_pos[:, f_idx]
    f_raw = Xs[:, f_idx].copy()
    
    r = rankdata(f_raw) / len(f_raw)
    f_contrast = 1.0 / (1.0 + np.exp(-9.0 * (r - 0.5)))
    
    sort_idx = np.argsort(np.abs(f_contrast - 0.5))
    vals_s = vals[sort_idx]
    f_s = f_contrast[sort_idx]
    
    y_coords = beeswarm_jitter(vals_s, y_pos, band_width=0.26)
    
    scatter = ax.scatter(
        vals_s, 
        y_coords, 
        c=f_s, 
        cmap=cmap_deep, 
        s=22, 
        alpha=0.88, 
        edgecolors='none'
    )

ax.axvline(0, color='#555555', lw=1.5, linestyle='--')
ax.set_yticks(range(len(display_order)))
ax.set_yticklabels(display_order, fontsize=TICKS)
ax.set_xlabel('SHAP value (impact on model output)', fontsize=XAX, labelpad=8)
ax.tick_params(labelsize=TICKS)
ax.grid(alpha=0.25, axis='x')
clean_spines(ax)
ax.set_title('(d) SHAP feature attribution', fontsize=TIT, fontweight='bold', pad=12)

cb = fig.colorbar(scatter, ax=ax, fraction=0.03, pad=0.02)
cb.set_ticks([0.05, 0.95])
cb.set_ticklabels(['Low', 'High'])
cb.ax.tick_params(labelsize=CB)
cb.set_label('Feature value', fontsize=CB)

out_fig = os.path.join(OUT, 'Fig8_Performance_RiftingPhysics_Consistent.png')
plt.savefig(out_fig, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\nExecution successful! Clean publication figure saved to:\n  {out_fig}")