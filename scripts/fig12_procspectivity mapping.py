"""
Fig14_Unified_4Panel.py  (v3 -- target-fairway diamonds REMOVED from panel (c);
the figure no longer reads NewTargets_13lay.csv at all.)
  (a) Continuous prospectivity index      (b) Model uncertainty (inter-fold sigma)
  (c) Ordinal prospectivity classes       (d) Class area distribution
"""
import os, glob, json, warnings
import numpy as np, pandas as pd, rasterio
from scipy.spatial import cKDTree
from scipy import ndimage as _nd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'ps.fonttype':42,
                     'figure.facecolor':'white','savefig.facecolor':'white'})

base = r"D:\EARS\central(southern)MER_geothermal"
ml = os.path.join(base, "ML_Data"); OUT = os.path.join(base, "Final_Lineament_Products")
H, W = 400, 300; CELL = 0.05
LON_MIN, LON_MAX = 30.0, 45.0; LAT_NORTH, LAT_SOUTH = 15.0, -5.0
OCEAN_COLOR = '#a9cce3'
CLASS_EDGES = [0.15, 0.35, 0.60]; CLASS_NAMES = ['Low', 'Moderate', 'High', 'Very high']
CLASS_MIDS = [0.075, 0.25, 0.475, 0.80]
VH_BOUND = 0.60
LOW_COLOR = '#e6e6e6'   # light neutral grey for the Low class

# ---- layout: top row UP, bottom row DOWN (kills the xlabel/title overlap) ----
TOP_Y, TOP_H = 0.55, 0.40
BOT_Y, BOT_H = 0.06, 0.38

def find(pats, dirs=(OUT, ml, os.path.join(base, "Data_sources"))):
    for d in dirs:
        for p in pats:
            h = sorted(glob.glob(os.path.join(d, p)))
            if h: return h[0]
    return None
def rc(lat, lon):
    return (np.clip(((LAT_NORTH - np.asarray(lat, float)) / CELL).astype(int), 0, H - 1),
            np.clip(((np.asarray(lon, float) - LON_MIN) / CELL).astype(int), 0, W - 1))

# ===================== 1. cached rasters + masks (NO target catalogue needed) =====================
prob_path = find(["RF_Prospectivity_13lay.tif"]); sig_path = find(["RF_InterFoldSigma_13lay.tif"])
if not all([prob_path, sig_path]):
    raise FileNotFoundError("Missing cached Fig14 products. Run Fig14_Prospectivity_TwoPanel.py first.")
with rasterio.open(prob_path) as s: prob = s.read(1).astype('float32')
prob = np.where(prob <= -9998, np.nan, prob)
with rasterio.open(sig_path) as s: unc = s.read(1).astype('float32')
unc = np.where(unc <= -9998, np.nan, unc)

stack_path = find(["EARS_RF_Predictors_14band.tif", "*14band*.tif"])
mf_path = find(["EARS_RF_Predictors_manifest.csv"])
with rasterio.open(stack_path) as s: raw14 = s.read().astype('float32')
raw14 = np.where(raw14 <= -9998, np.nan, raw14)
names14 = list(pd.read_csv(mf_path)['name']) if mf_path else []
stack13 = np.delete(raw14, names14.index('hf_uncert'), axis=0)
LAYERS13 = [n for n in names14 if n != 'hf_uncert']
finite13 = np.isfinite(stack13).all(0)
elev = stack13[LAYERS13.index('elevation')]
subsea = np.isfinite(elev) & (elev < 0)
lab, _ = _nd.label(subsea, structure=np.ones((3, 3)))
blab = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
blab.discard(0)
open_sea = np.isin(lab, list(blab)) if blab else np.zeros((H, W), bool)
om = find(["ocean_mask.npy", "land_mask.npy"], dirs=(ml, OUT))
if om is not None:
    _m = np.load(om).astype(bool); land = _m if float(_m.mean()) > 0.5 else ~_m
else:
    land = ~(open_sea | (~np.isfinite(elev)))
ocean = ~land; valid = land & finite13
n_pool = int(valid.sum())

# ===================== 2. classes + stats =====================
cls = np.full((H, W), -1, np.int8)
cls[valid] = np.digitize(prob[valid], CLASS_EDGES).astype(np.int8)
area_frac = np.array([np.sum(cls[valid] == c) for c in range(4)]) / n_pool

site_file = find(["EARS_geothermal_sites_ALL.csv"], dirs=(ml,))
sd = pd.read_csv(site_file); sd.columns = [c.strip() for c in sd.columns]
slo = next(c for c in sd.columns if 'lon' in c.lower()); sla = next(c for c in sd.columns if 'lat' in c.lower())
lon_s = sd[slo].astype(float).values; lat_s = sd[sla].astype(float).values
keep = (lon_s >= LON_MIN) & (lon_s <= LON_MAX) & (lat_s >= LAT_SOUTH) & (lat_s <= LAT_NORTH)
sd = sd.loc[keep].reset_index(drop=True); n_sites = len(sd)

# ===================== 3. colormaps / styling =====================
oasis_warm = ['#7A0000', '#A50000', '#D61A00', '#FF3B00', '#FF7F00', '#FFA500', '#FFD700', '#FFFF00',
              '#7CFC00', '#00E5FF', '#0080FF', '#0000CD', '#000066']
CMAP_REV = LinearSegmentedColormap.from_list('WarmRev', list(reversed(oasis_warm)), N=512)
CMAP_REV_M = CMAP_REV.copy(); CMAP_REV_M.set_bad(OCEAN_COLOR)
VIRIDIS_M = plt.get_cmap('viridis').copy(); VIRIDIS_M.set_bad(OCEAN_COLOR)

cls_cols = [CMAP_REV(m) for m in CLASS_MIDS]
cls_cols[0] = LOW_COLOR                      # Low class recoloured
CLASS_CMAP = ListedColormap(cls_cols); CLASS_CMAP.set_bad(OCEAN_COLOR)
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], CLASS_CMAP.N)
def class_rgb(c): return np.array(CLASS_CMAP(c)[:3])

EAST = [(42.5, 15), (41.7, 12.8), (41.2, 11.7), (40.2, 10.2), (39.2, 8.7), (38.4, 7.2), (37.4, 5.6), (36.8, 4.2), (36.4, 2.2), (36.2, 0.6), (36.1, -0.9), (36.2, -2.6), (36.4, -4.2), (36.6, -5)]
REDSEA = [(41.2, 11.7), (40.4, 13.2), (39.6, 15)]; ADEN = [(41.6, 11.4), (43.2, 11.7), (45, 11.2)]
WEST = [(31.4, 3.8), (30.9, 2.6), (30.4, 1.4), (30.0, 0.2), (29.8, -1.2), (30.0, -2.8), (30.2, -4.4), (30.4, -5)]
COUNTRIES = {'ETHIOPIA': (37.6, 10.2), 'KENYA': (39.8, 0.8), 'TANZANIA': (34.5, -4.2), 'UGANDA': (32.3, 2.0),
             'ERITREA': (38.3, 14.2), 'DJIBOUTI': (43.4, 10.9), 'SOMALIA': (43.2, 4.5), 'S. SUDAN': (31.6, 6.5), 'RWANDA': (31.2, -2.0)}
LAKES = {'L. Victoria': (33.0, -1.0), 'L. Turkana': (36.1, 3.5), 'L. Tana': (37.2, 11.7)}
CITIES = {'Addis Ababa': (38.74, 9.02), 'Nairobi': (36.82, -1.29)}
LBL = dict(fontsize=20, fontweight='bold', color='darkred', zorder=11, bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=1.2))
OCEAN_TXT = dict(color='#0f3d64', style='italic', fontweight='bold', ha='center', va='center', zorder=15,
                 path_effects=[pe.withStroke(linewidth=3.2, foreground='white')])
TIT = 26; XAX = 24; YAX = 24; TICKS = 20; INSIDE = 20; CB = 18
sea_patch = Patch(fc=OCEAN_COLOR, ec='#1b2733', label='Masked sea')
LEG = dict(loc='lower right', bbox_to_anchor=(1.0, 0.0), fontsize=15.5, framealpha=0.98,
           facecolor='white', edgecolor='#555555', borderpad=0.45, labelspacing=0.35,
           handletextpad=0.5, handlelength=1.8)

def style_ax(ax):
    ax.set_xlim(30, 45); ax.set_ylim(-5, 15)
    ax.set_xticks(np.arange(30, 46, 5)); ax.set_yticks(np.arange(-5, 16, 5))
    ax.tick_params(which='both', direction='in', labelsize=TICKS, pad=5)
    ax.set_xlabel('Longitude (°E)', fontsize=XAX, labelpad=8)
    ax.set_ylabel('Latitude (°N)', fontsize=YAX, labelpad=8)
def coast(ax):
    ax.contour(land.astype(float), levels=[0.5], extent=[30, 45, -5, 15],
               origin='upper', colors='#1b2733', linewidths=1.2, zorder=7)
def overlays(ax):
    coast(ax)
    for line in [EAST, REDSEA, ADEN, WEST]:
        x, y = zip(*line); ax.plot(x, y, 'r-', lw=1.2, alpha=0.9, zorder=8)
    ax.text(41.6, 12.8, 'Afar', **LBL); ax.text(39.0, 8.8, 'MER', rotation=70, **LBL)
    ax.text(37.0, 0.6, 'Kenya Rift', rotation=80, **LBL); ax.text(30.3, 2.4, 'Albertine', rotation=65, **LBL)
    for n, (x, y) in COUNTRIES.items():
        ax.text(x, y, n, fontsize=INSIDE - 2, fontweight='bold', color='#111111', ha='center',
                bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=1.2), zorder=10)
    for n, (x, y) in LAKES.items():
        ax.text(x, y, n, fontsize=INSIDE - 4, fontstyle='italic', fontweight='bold', color='blue', ha='center',
                bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=1), zorder=10)
    for n, (x, y) in CITIES.items():
        ax.plot(x, y, 's', ms=8, mfc='black', mec='white', zorder=9)
        dx = -0.15 if n == 'Addis Ababa' else 0.15; ha = 'right' if n == 'Addis Ababa' else 'left'
        ax.text(x + dx, y, n, fontsize=INSIDE - 4, fontweight='bold', color='black', ha=ha, va='center',
                bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=1), zorder=10)
    ax.text(42.3, 14.1, 'Red Sea', fontsize=INSIDE - 5, rotation=-38, **OCEAN_TXT)
    ax.text(44.2, 11.9, 'Gulf of Aden', fontsize=INSIDE - 5, **OCEAN_TXT)
    ax.text(42.8, -1.0, 'Indian Ocean', fontsize=INSIDE - 2, **OCEAN_TXT)
def setleg(ax, extra):
    lg = ax.legend(handles=extra + [Line2D([], [], color='red', lw=2.8, label='Rift axis'), sea_patch], **LEG)
    lg.set_zorder(20); lg.get_frame().set_edgecolor('#555555'); lg.get_frame().set_linewidth(0.9)

prob_m = np.ma.masked_where(ocean, prob); unc_m = np.ma.masked_where(ocean, unc)
cls_m = np.ma.masked_where(~valid, cls.astype(float))
lonc = LON_MIN + CELL * (np.arange(W) + 0.5); latc = LAT_NORTH - CELL * (np.arange(H) + 0.5)

# ===================== 4. FOUR PANELS (overlap-free v2 geometry; NO targets in (c)) =====================
fig = plt.figure(figsize=(20, 18)); fig.patch.set_facecolor('white')

# ---- (a) prospectivity (top-left) ----
ax_a = fig.add_axes([0.045, TOP_Y, 0.40, TOP_H])
im_a = ax_a.imshow(prob_m, extent=[30, 45, -5, 15], origin='upper', cmap=CMAP_REV_M,
                   norm=PowerNorm(gamma=0.5, vmin=0, vmax=1), aspect='auto', interpolation='bilinear')
ax_a.contour(lonc, latc, prob, levels=[0.7], colors='black', linewidths=1.6, linestyles='--', zorder=9)
overlays(ax_a); setleg(ax_a, [Line2D([], [], color='black', ls='--', lw=2.5, label='Prospectivity >= 0.7')])
style_ax(ax_a); ax_a.set_title('(a) Geothermal prospectivity (13-layer index)', fontsize=TIT, fontweight='bold', pad=10)
cb_a = plt.colorbar(im_a, cax=fig.add_axes([0.455, TOP_Y + 0.02, 0.010, TOP_H - 0.04])); cb_a.ax.tick_params(labelsize=CB)
cb_a.ax.text(0.5, 1.01, 'Index', transform=cb_a.ax.transAxes, fontsize=INSIDE, fontweight='bold', ha='left', va='bottom')

# ---- (b) model uncertainty (top-right) ----
ax_b = fig.add_axes([0.58, TOP_Y, 0.345, TOP_H])
im_b = ax_b.imshow(unc_m, extent=[30, 45, -5, 15], origin='upper', cmap=VIRIDIS_M,
                   vmin=np.nanpercentile(unc[valid], 2), vmax=np.nanpercentile(unc[valid], 98),
                   aspect='auto', interpolation='bilinear')
overlays(ax_b); setleg(ax_b, [])
style_ax(ax_b); ax_b.set_title('(b) Model uncertainty (inter-fold $\sigma$)', fontsize=TIT, fontweight='bold', pad=10)
cb_b = plt.colorbar(im_b, cax=fig.add_axes([0.935, TOP_Y + 0.02, 0.010, TOP_H - 0.04])); cb_b.ax.tick_params(labelsize=CB)
cb_b.ax.text(0.5, 1.01, '$\sigma$', transform=cb_b.ax.transAxes, fontsize=INSIDE, fontweight='bold', ha='left', va='bottom')

# ---- (c) classified map (bottom-left; target diamonds REMOVED) ----
ax_c = fig.add_axes([0.045, BOT_Y, 0.40, BOT_H])
im_c = ax_c.imshow(cls_m, extent=[30, 45, -5, 15], origin='upper', cmap=CLASS_CMAP, norm=CLASS_NORM,
                   aspect='auto', interpolation='nearest')
ax_c.contour(lonc, latc, prob, levels=[VH_BOUND], colors='black', linewidths=1.7, zorder=9)
overlays(ax_c)
lg_c = ax_c.legend(handles=[Line2D([], [], color='black', lw=1.7, label=f'Very-high class ($\geq${VH_BOUND})'),
                            Line2D([], [], color='red', lw=2.2, label='Rift axis'), sea_patch], **LEG)
lg_c.set_zorder(20)
style_ax(ax_c); ax_c.set_title('(c) Classified geothermal prospectivity', fontsize=TIT, fontweight='bold', pad=10)
dummy = plt.cm.ScalarMappable(norm=CLASS_NORM, cmap=CLASS_CMAP); dummy.set_array([])
cb_c = plt.colorbar(dummy, cax=fig.add_axes([0.455, BOT_Y + 0.02, 0.010, BOT_H - 0.04]), ticks=[0, 1, 2, 3])
cb_c.ax.set_yticklabels(CLASS_NAMES, fontsize=CB); cb_c.ax.tick_params(labelsize=CB, pad=4)

# ---- (d) class area distribution (bottom-right; Low bar inherits grey) ----
ax_d = fig.add_axes([0.62, BOT_Y + 0.02, 0.30, BOT_H - 0.04])
DISP = [3, 2, 1, 0]; yp = np.array([3, 2, 1, 0]); w = 0.62
af = area_frac[DISP] * 100
for k, c in enumerate(DISP):
    ax_d.barh(yp[k], af[k], height=w, color=class_rgb(c), edgecolor='black', lw=0.9, zorder=4)
    ax_d.text(af[k] + 1.5, yp[k], f'{af[k]:.1f}%', va='center', ha='left',
              fontsize=22, fontweight='bold', color='#1a1a1a', zorder=6)
ax_d.set_yticks(yp); ax_d.set_yticklabels([CLASS_NAMES[c] for c in DISP], fontsize=20)
ax_d.set_ylim(-0.7, 3.7); ax_d.set_xlim(0, 100)
ax_d.set_xlabel('Area of modelling pool (%)', fontsize=XAX, labelpad=8)
ax_d.tick_params(labelsize=22); ax_d.grid(alpha=0.22, axis='x')
ax_d.spines['top'].set_visible(False); ax_d.spines['right'].set_visible(False)
ax_d.set_title('(d) Class area distribution', fontsize=TIT, fontweight='bold', pad=10)

plt.tight_layout(pad=2.5, h_pad=4.0, w_pad=3.0)
png = os.path.join(OUT, 'Fig14_Unified_4Panel.png'); pdf = os.path.join(OUT, 'Fig14_Unified_4Panel.pdf')
plt.savefig(png, dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(pdf, bbox_inches='tight', facecolor='white'); plt.show()
print("Saved:", png, pdf, sep="\n  ")