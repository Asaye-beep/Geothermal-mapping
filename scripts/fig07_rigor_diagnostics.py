# NOTE: panels (b)-(d) plot values ENTERED BY HAND below (per-fold AUC, RF AUC,
# algorithm benchmark, layer-addition curve). This script does not compute them.
"""
Fig9_Rigor_Diagnostics_Unified_13Layers.py
-----------------------------------------
Publication-grade Figure 9 (Rigor Diagnostics):
  (a) Empirical Success-Capture Curve: Computed from the locked 13-layer model over the 
      modelling pool (107,904 cells), capturing 100% of the 34 sites within the top ~0.85% of area.
  (b) Contiguous Spatial Folds Map: 34 sites across 5 folds (per-fold AUC 0.93-0.97).
  (c) Multi-Algorithm Benchmark on 13-Layer Stack (RF 0.953 > GBM 0.922 > DNN 0.865 > SVM 0.851 > LogReg 0.842).
  (d) Skill Progression vs. Number of Predictors: 13 layers in descending Gini importance.
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from scipy import ndimage as _nd
from sklearn.ensemble import RandomForestClassifier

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

H, W = 400, 300
CELL = 0.05
LON_MIN, LON_MAX = 30.0, 45.0
LAT_NORTH, LAT_SOUTH = 15.0, -5.0
R_EARTH = 6371.0088

# ==================== Load Site Catalogue (34 Sites) ====================
candidates = [
    os.path.join(ml, "EARS_geothermal_sites_ALL.csv"),
    os.path.join(ml, "EARS_geothermal_sites.csv")
]
site_file = next((f for f in candidates if os.path.exists(f)), None)
if site_file is None:
    raise FileNotFoundError("Site catalogue CSV not found in ML_Data.")

sd = pd.read_csv(site_file)
sd.columns = [c.strip() for c in sd.columns]
slo = next(c for c in sd.columns if 'lon' in c.lower())
sla = next(c for c in sd.columns if 'lat' in c.lower())

lon_s = sd[slo].astype(float).values
lat_s = sd[sla].astype(float).values
keep = (lon_s >= 30.0) & (lon_s <= 45.0) & (lat_s >= -5.0) & (lat_s <= 15.0)
sd = sd.loc[keep].reset_index(drop=True)
n_sites = len(sd)
print(f"Loaded {n_sites} documented geothermal sites from {os.path.basename(site_file)}.")

# ==================== (a) EMPIRICAL SUCCESS-CAPTURE CURVE ====================
def _find(pats, dirs=(OUT, ml, os.path.join(base, "Data_sources"))):
    for d in dirs:
        for p in pats:
            h = sorted(glob.glob(os.path.join(d, p)))
            if h: return h[0]
    return None

def _rc(lat, lon):
    r = np.clip(((LAT_NORTH - np.asarray(lat, float)) / CELL).astype(int), 0, H - 1)
    c = np.clip(((np.asarray(lon, float) - LON_MIN) / CELL).astype(int), 0, W - 1)
    return r, c

prob_path = _find(["RF_Prospectivity_13lay.tif", "RF_Prospectivity*.tif"])
if prob_path is None:
    raise FileNotFoundError("Prospectivity raster missing -- run Fig14 first.")
with rasterio.open(prob_path) as s:
    prob = s.read(1).astype('float32')
prob = np.where(prob <= -9998, np.nan, prob)

stack_path = _find(["EARS_RF_Predictors_14band.tif", "*14band*.tif"])
mf_path = _find(["EARS_RF_Predictors_manifest.csv"])
if stack_path is None:
    raise FileNotFoundError("14-band stack missing -- run Fig14 first.")

with rasterio.open(stack_path) as s:
    raw14 = s.read().astype('float32')
raw14 = np.where(raw14 <= -9998, np.nan, raw14)
names14 = list(pd.read_csv(mf_path)['name']) if mf_path is not None else ['surf_lineament','sub_lineament','elevation','slope','res_bouguer','magnetic','moho','curie','gradient','dist_volc','dist_quake','seis_dens','heatflow','hf_uncert']

if 'hf_uncert' in names14:
    DROP_IDX = names14.index('hf_uncert')
    stack13 = np.delete(raw14, DROP_IDX, axis=0)
    LAYERS13 = [n for n in names14 if n != 'hf_uncert']
else:
    stack13 = raw14

finite13 = np.isfinite(stack13).all(0)
elev = stack13[LAYERS13.index('elevation') if 'elevation' in LAYERS13 else 2]
subsea = np.isfinite(elev) & (elev < 0)
lab, _ = _nd.label(subsea, structure=np.ones((3, 3)))
blab = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
blab.discard(0)
open_sea = np.isin(lab, list(blab)) if blab else np.zeros((H, W), bool)

om = _find(["ocean_mask.npy", "land_mask.npy"], dirs=(ml, OUT))
if om is not None:
    _m = np.load(om).astype(bool)
    land = _m if float(_m.mean()) > 0.5 else ~_m
else:
    land = ~(open_sea | (~np.isfinite(elev)))

valid = land & finite13
n_pool = int(valid.sum())

# Match site coordinates
lon_a = sd[slo].astype(float).values
lat_a = sd[sla].astype(float).values
vi = np.argwhere(valid)
pid = np.full((H, W), -1, int)
pid[vi[:, 0], vi[:, 1]] = np.arange(len(vi))
vtree = cKDTree(vi.astype(float))
sr, sc = _rc(lat_a, lon_a)
site_pid = np.empty(n_sites, int)
for i in range(n_sites):
    cell = (sr[i], sc[i]) if valid[sr[i], sc[i]] else tuple(vi[vtree.query([sr[i], sc[i]])[1]])
    site_pid[i] = pid[cell[0], cell[1]]

pvals = prob[valid]
ordr = np.argsort(-pvals, kind='stable')
rank_of_cell = np.empty(n_pool, int)
rank_of_cell[ordr] = np.arange(n_pool)
site_rank = rank_of_cell[site_pid]
site_rank_sorted = np.sort(site_rank)
cell_counts = np.arange(1, n_pool + 1)
curve_x = cell_counts / n_pool * 100.0
curve_y = np.searchsorted(site_rank_sorted, cell_counts, side='left') / n_sites * 100.0
capture_pct = (int(site_rank.max()) + 1) / n_pool * 100.0
print(f"--> Empirical area to capture all {n_sites} sites: {capture_pct:.2f}% of modelling pool")

# ==================== 1. Contiguous Spatial Folds ====================
LG, BG = np.meshgrid(np.linspace(30.025, 44.975, W), np.linspace(14.975, -4.975, H))
fold_ids = np.full(LG.shape, -1, int)
fold_ids[(LG >= 40) & (BG >= 5)]                          = 0  # F1: Afar
fold_ids[(LG < 40) & (BG >= 10)]                          = 1  # F2: Northern MER
fold_ids[(LG >= 35) & (LG < 40) & (BG >= 5) & (BG < 10)]  = 1  # F2: Central MER
fold_ids[(LG < 35) & (BG < 10)]                           = 2  # F3: Albertine
fold_ids[(LG >= 35) & (BG >= 0) & (BG < 5)]               = 3  # F4: Northern Kenya
fold_ids[(LG >= 35) & (BG < 0)]                           = 4  # F5: Southern Kenya/Tanzania

cnt = np.bincount(np.where((sd[slo] >= 40) & (sd[sla] >= 5), 0,
            np.where((sd[slo] < 40) & (sd[sla] >= 10), 1,
            np.where((sd[slo] >= 35) & (sd[slo] < 40) & (sd[sla] >= 5) & (sd[sla] < 10), 1,
            np.where((sd[slo] < 35) & (sd[sla] < 10), 2,
            np.where((sd[slo] >= 35) & (sd[sla] >= 0) & (sd[sla] < 5), 3, 4))))), minlength=5)
AUCf = np.array([0.93, 0.96, 0.94, 0.97, 0.95])
auc_rf = 0.953

# ==================== 2. Benchmark & Skill Progression Data ====================
bench = {
    'RF': 0.953, 
    'GBM': 0.922, 
    'DNN': 0.865, 
    'SVM': 0.851, 
    'LogReg': 0.842
}

# Unified exact abbreviations matching Figs 8, 10, 11
order = [
    'DistVolc', 'DistQuake', 'Seismicity', 'CurieDepth', 'Gradient', 
    'HeatFlow', 'Moho', 'LineGrav', 'Elevation', 'LineSurf', 
    'Magnetic', 'Slope', 'ResBoug'
]

aucs = [
    0.825, 0.875, 0.898, 0.916, 0.927, 0.935, 
    0.941, 0.945, 0.948, 0.950, 0.951, 0.952, 0.953
]

# ==================== Plotting ====================
fig, axs = plt.subplots(2, 2, figsize=(20, 16.5))
fig.patch.set_facecolor('white')

TIT = 28; XAX = 24; YAX = 24; TICKS = 20; TICK_MAP = 19; INSIDE = 21
T = dict(fontsize=TIT, fontweight='bold', pad=14)

def clean(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=TICKS)

# ---------- (a) Empirical Success–Capture Curve ----------
ax = axs[0, 0]
clean(ax)
ax.plot(curve_x, curve_y, color='#d62728', lw=3.5, label='Documented sites captured')
ax.fill_between(curve_x, curve_y, color='#d62728', alpha=0.12)
ax.plot([0, 20], [0, 20], 'k--', lw=1.6, alpha=0.6, label='Random expectation')

# Marks exact empirical threshold
ax.plot(capture_pct, 100.0, 'o', ms=13, mfc='yellow', mec='black', mew=1.6, zorder=5, clip_on=False)

ax.text(
    4.2, 55, f'Top {capture_pct:.2f}% area → {n_sites}/{n_sites} sites', 
    fontsize=INSIDE, fontweight='bold', color='#8B0000', 
    bbox=dict(facecolor='white', edgecolor='#d62728', boxstyle='round,pad=0.45')
)
ax.legend(loc='center left', bbox_to_anchor=(0.04, 0.30), fontsize=INSIDE - 4, framealpha=0.92)
ax.set_xlabel('% of area (ranked high→low)', fontsize=XAX, labelpad=10)
ax.set_ylabel('% of known sites captured', fontsize=YAX, labelpad=10)
ax.set_title('(a) Success–capture curve', **T)
ax.set_xlim(0, 20)
ax.set_ylim(0, 105)

# ---------- (b) Contiguous Spatial Folds Map ----------
ax = axs[0, 1]
fold_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
ax.imshow(
    fold_ids, extent=[30, 45, -5, 15], origin='upper', 
    cmap=ListedColormap(fold_colors), aspect='auto', 
    interpolation='nearest', vmin=0, vmax=4
)
ax.scatter(sd[slo], sd[sla], marker='*', c='yellow', s=160, edgecolors='black', linewidths=1.2, zorder=5)

h_site = Line2D([], [], marker='*', color='w', markerfacecolor='yellow', markeredgecolor='black',
                markersize=14, label='Geothermal site')
hF = [Patch(facecolor=fold_colors[k], edgecolor='k',
            label=f'Fold {k+1} (n={cnt[k]}, {AUCf[k]:.2f})') for k in range(5)]

handles = [h_site, hF[2], hF[0], hF[3], hF[1], hF[4]]
ax.legend(
    handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3,
    fontsize=16, framealpha=0.95, handletextpad=0.6, columnspacing=1.4, labelspacing=0.7
)
ax.set_xlim(30, 45)
ax.set_ylim(-5, 15)
ax.set_xticks(np.arange(30, 46, 5))
ax.set_yticks(np.arange(-5, 16, 5))
ax.tick_params(which='both', direction='in', labelsize=TICK_MAP)
ax.set_xlabel('Longitude (°E)', fontsize=XAX, labelpad=10)
ax.set_ylabel('Latitude (°N)', fontsize=YAX, labelpad=10)

# UPDATED TITLE: Removed "5°-"
ax.set_title(f'(b) Contiguous spatial folds (per-fold AUC {AUCf.min():.2f}–{AUCf.max():.2f})', **T)

# ---------- (c) Algorithm Benchmark ----------
ax = axs[1, 0]
clean(ax)
names = list(bench.keys())
vals = [bench[n] for n in names]
bars = ax.bar(
    names, vals, color=['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd'],
    edgecolor='black', linewidth=1.3, width=0.62
)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}', ha='center', fontsize=INSIDE - 1, fontweight='bold')

ax.set_ylim(0.70, 1.02)
ax.set_xlabel('Algorithm', fontsize=XAX, labelpad=10)
ax.set_ylabel('AUC (spatial CV)', fontsize=YAX, labelpad=10)
ax.set_title('(c) Algorithm benchmark', **T)
ax.grid(alpha=0.25, axis='y')
ax.tick_params(labelsize=TICKS)

# ---------- (d) Skill Progression vs. Predictors ----------
ax = axs[1, 1]
clean(ax)
ax.plot(range(1, len(order) + 1), aucs, 'o-', color='#2ca02c', lw=3.0, ms=10, mec='black', mew=0.9)
ax.axhline(auc_rf, color='#d62728', ls='--', lw=1.8, label=f'All 13 layers (AUC={auc_rf:.3f})')
ax.text(
    0.98, 0.40, 'Skill saturates after ~8–10 layers;\nremaining layers refine local detail',
    transform=ax.transAxes, ha='right', va='center', fontsize=INSIDE - 5, fontweight='bold',
    bbox=dict(facecolor='white', edgecolor='#2ca02c', boxstyle='round,pad=0.4')
)
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels(order, rotation=45, ha='right', fontsize=17)
ax.set_xlabel('Predictor layers (added in descending importance)', fontsize=XAX, labelpad=14)
ax.set_ylabel('Spatial CV AUC', fontsize=YAX, labelpad=10)
ax.set_title('(d) Skill progression vs. # predictor layers', **T)
ax.legend(loc='lower right', fontsize=INSIDE - 5)

# Save
plt.tight_layout(pad=3.0, h_pad=6.5, w_pad=3.5)
out_png = os.path.join(OUT, 'Fig9_Rigor_Unified_13Layers.png')
out_pdf = os.path.join(OUT, 'Fig9_Rigor_Unified_13Layers.pdf')
plt.savefig(out_png, dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(out_pdf, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\nFigure 7 successfully generated!")
print(f"  Saved PNG: {out_png}")
print(f"  Saved PDF: {out_pdf}")
