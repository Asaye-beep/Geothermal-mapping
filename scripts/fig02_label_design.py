"""
Fig2_LabelDesign_v7.py  --  v6 science + LAYOUT-ONLY fix (title collision).
v6 rendered all six panels with the verified A1/A2 ledger (pool 108,220; E 104,257 /
H1 3,855 / H2 20,338; 108 pos / 34.0 / 432 bg; folds [4,10,4,7,9]); no clipping warning,
no 'meta NOT subset', coast/overlay/dots all correct.  The ONLY defect was typographic:
the long map titles (50-60 char @ 22-23 pt) overflowed their ~7-in columns and the (b)
and (c) titles merged on screen.  v7 shortens every title to <=28 char, drops map-title
font to 16 pt, widens the figure and increases wspace, and nudges the (d) corridor-edge
anchor.  DATA BLOCK (sec 1-6, 9) IS UNCHANGED FROM v6.
Panels: (a) conceptual | (b) E map | (c) H1 map | (d) H2 map | (e) composition | (f) folds.
"""
import glob, json, os, warnings, logging
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, Wedge
from scipy.spatial import cKDTree
from scipy import ndimage as _nd
import rasterio

warnings.filterwarnings("ignore")
logging.getLogger("rasterio").setLevel(logging.ERROR)        # silences 'meta NOT subset'
plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42,
                     "ps.fonttype": 42, "figure.facecolor": "white",
                     "savefig.facecolor": "white"})

# ============================ paths / grid / locked constants ============================
base = r"D:\EARS\central(southern)MER_geothermal"
ml   = os.path.join(base, "ML_Data")
dsd  = os.path.join(base, "Data_sources")
OUT  = os.path.join(base, "Final_Lineament_Products"); os.makedirs(OUT, exist_ok=True)
H, W = 400, 300; CELL = 0.05
LON_MIN, LON_MAX = 30.0, 45.0
LAT_NORTH, LAT_SOUTH = 15.0, -5.0
R_EARTH = 6371.0088
POS_R, EXCL_R, BG_RATIO = 5.5, 40.0, 4
CORRIDOR_KM = 100.0
EXPECTED_POS, EXPECTED_BG, EXPECTED_EFFW = 108, 432, 34.0
EXPECTED_FOLD_SITES = [4, 10, 4, 7, 9]

def find(pats, dirs=(OUT, ml, dsd)):
    for d in dirs:
        for p in pats:
            h = sorted(glob.glob(os.path.join(d, p)))
            if h: return h[0]
    return None

# ============================ 1. locked stack -> finite13 (A1) ============================
stack_path = find(["EARS_RF_Predictors_14band.tif", "*14band*.tif"])
mf_path    = find(["EARS_RF_Predictors_manifest.csv"])
if stack_path is None or mf_path is None:
    raise FileNotFoundError("Locked 14-band stack / manifest missing (run Fig.14/export first).")
with rasterio.open(stack_path) as s:
    raw14 = s.read().astype("float32")
raw14 = np.where(raw14 <= -9998, np.nan, raw14)
names14 = list(pd.read_csv(mf_path)["name"])
stack13 = np.delete(raw14, names14.index("hf_uncert"), axis=0)
LAYERS  = [n.lower() for n in names14 if n != "hf_uncert"]
assert stack13.shape[0] == 13
finite13 = np.isfinite(stack13).all(0)
iDV  = [i for i, n in enumerate(LAYERS) if "volc" in n][0]
iEL  = [i for i, n in enumerate(LAYERS) if "elev" in n or "dem" in n][0]
dist_volc = stack13[iDV]; elev = stack13[iEL]
print(f"[stack] {os.path.basename(stack_path)} -> 13 layers; finite13 = {int(finite13.sum()):,}/{H*W:,}")

# ============================ 2. land mask (ocean_mask preferred) ============================
om = find(["ocean_mask.npy", "land_mask.npy"], dirs=(ml, OUT))
if om is not None:
    m = np.load(om).astype(bool); m = m.reshape(H, W) if m.size == H*W else m
    land = m if float(m.mean()) > 0.5 else ~m; mask_src = os.path.basename(om)
else:
    subsea = np.isfinite(elev) & (elev < 0)
    lab, _ = _nd.label(subsea, structure=np.ones((3,3)))
    bl = set(lab[0,:])|set(lab[-1,:])|set(lab[:,0])|set(lab[:,-1]); bl.discard(0)
    open_sea = np.isin(lab, list(bl)) if bl else np.zeros((H,W), bool)
    land = ~(open_sea | (~np.isfinite(elev))); mask_src = "DEM topology"
valid = land & finite13; n_pool = int(valid.sum()); n_land = int(land.sum())
print(f"[mask] {mask_src}; land={n_land:,}; pool={n_pool:,}")

# ============================ 3. sites + exact great-circle distance ============================
site_file = find(["EARS_geothermal_sites_ALL.csv", "EARS_geothermal_sites.csv"], dirs=(ml,))
sd = pd.read_csv(site_file); sd.columns = [c.strip() for c in sd.columns]
slo = next(c for c in sd.columns if "lon" in c.lower())
sla = next(c for c in sd.columns if "lat" in c.lower())
scountry = next((c for c in sd.columns if "country" in c.lower()), None)
sstatus  = next((c for c in sd.columns if "status"  in c.lower()), None)
lon_s = sd[slo].astype(float).values; lat_s = sd[sla].astype(float).values
keep = (lon_s>=LON_MIN)&(lon_s<=LON_MAX)&(lat_s>=LAT_SOUTH)&(lat_s<=LAT_NORTH)
sd = sd.loc[keep].reset_index(drop=True); lon_s, lat_s = lon_s[keep], lat_s[keep]
n_sites = len(sd)
lonc = LON_MIN + CELL*(np.arange(W)+0.5); latc = LAT_NORTH - CELL*(np.arange(H)+0.5)
LG, BG = np.meshgrid(lonc, latc)
def ll_to_xyz(lon, lat):
    lo = np.radians(np.asarray(lon,float)); la = np.radians(np.asarray(lat,float))
    return np.column_stack((np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)))
chord, nn_flat = cKDTree(ll_to_xyz(lon_s,lat_s)).query(ll_to_xyz(LG.ravel(),BG.ravel()))
d_site  = (2.0*R_EARTH*np.arcsin(np.clip(chord/2.0,0.0,1.0))).reshape(H,W)
nn_site = nn_flat.reshape(H,W)
print(f"[sites] in domain: {n_sites}")

# ============================ 4. folds ============================
def fold_of(lon, lat):
    lon = np.asarray(lon,float); lat = np.asarray(lat,float); f = np.full(lon.shape,-1,int)
    f[(lon>=40)&(lat>=5)] = 0
    f[(lon<40)&(lat>=10)] = 1
    f[(lon>=35)&(lon<40)&(lat>=5)&(lat<10)] = 1
    f[(lon<35)&(lat<10)] = 2
    f[(lon>=35)&(lat>=0)&(lat<5)] = 3
    f[(lon>=35)&(lat<0)] = 4
    return f
site_fold = fold_of(lon_s, lat_s); cnt = np.bincount(site_fold, minlength=5)
assert cnt.sum()==n_sites
print(f"[folds] sites/fold = {cnt.tolist()}  ok={cnt.tolist()==EXPECTED_FOLD_SITES}")

# ============================ 5. labels + E/H1/H2 pools + EXACT draws ============================
pos_mask = valid & (d_site <= POS_R); n_pos = int(pos_mask.sum())
flat_pos = np.where(pos_mask.ravel())[0]; sites_rep = nn_site.ravel()[flat_pos]
cell_ct = np.bincount(sites_rep, minlength=n_sites)
pos_weight = float((1.0/np.maximum(1, cell_ct[sites_rep])).sum())

E_mask  = valid & (d_site >= EXCL_R);                       E_idx  = np.where(E_mask.ravel())[0]
H1_mask = valid & (d_site > POS_R) & (d_site < EXCL_R);     H1_idx = np.where(H1_mask.ravel())[0]
H2_mask = valid & (d_site >= EXCL_R) & (dist_volc <= CORRIDOR_KM); H2_idx = np.where(H2_mask.ravel())[0]
n_E, n_H1, n_H2 = len(E_idx), len(H1_idx), len(H2_idx)
n_bg  = min(n_E,  BG_RATIO*n_pos); bg_E  = E_idx [np.random.default_rng(42).choice(n_E,  size=n_bg,  replace=False)]
n_H1s = min(n_H1, BG_RATIO*n_pos); bg_H1 = H1_idx[np.random.default_rng(43).choice(n_H1, size=n_H1s, replace=False)]
n_H2s = min(n_H2, BG_RATIO*n_pos); bg_H2 = H2_idx[np.random.default_rng(44).choice(n_H2, size=n_H2s, replace=False)]
mdv_E  = float(np.nanmean(dist_volc.ravel()[bg_E]))
mdv_H1 = float(np.nanmean(dist_volc.ravel()[bg_H1]))
mdv_H2 = float(np.nanmean(dist_volc.ravel()[bg_H2]))
print(f"[labels] pos={n_pos} (eff {pos_weight:.1f}); E={n_E:,}/{n_bg} (mdv {mdv_E:.0f} km); "
      f"H1={n_H1:,}/{n_H1s} (mdv {mdv_H1:.0f} km); H2={n_H2:,}/{n_H2s} (mdv {mdv_H2:.0f} km)")
assert n_pos==EXPECTED_POS and abs(pos_weight-EXPECTED_EFFW)<0.05 and n_bg==EXPECTED_BG

# ============================ 6. composition ============================
countries = sd[scountry].astype(str).values if scountry else np.array([""]*n_sites)
statuses  = sd[sstatus].astype(str).values  if sstatus  else np.array([""]*n_sites)
def classify_setting(lon, lat, country):
    if lon < 34.0: return "Albertine"
    if lat >= 11.0 or country in ["Djibouti","Eritrea"]: return "Afar"
    if country=="Ethiopia" or "eth" in country.lower(): return "MER"
    return "Kenya Rift"
def classify_maturity(status):
    s = str(status).lower()
    return "Producing" if "produc" in s else ("Prospects" if "prospect" in s else "Manifestations")
settings = np.array([classify_setting(lon_s[i],lat_s[i],countries[i]) for i in range(n_sites)])
maturity = np.array([classify_maturity(statuses[i]) for i in range(n_sites)])
set_order=["Afar","MER","Kenya Rift","Albertine"]; mat_order=["Producing","Prospects","Manifestations"]
set_counts=[int(np.sum(settings==s)) for s in set_order]; mat_counts=[int(np.sum(maturity==m)) for m in mat_order]

# ============================ 7. styling  (v7: split title sizes) ============================
TITC, TITM = 18, 16          # chart / conceptual title  |  map title  (shortened strings)
LAB, TICK, ANN = 19, 17, 16
CHIP  = dict(facecolor="white", alpha=0.95, edgecolor="#888888", boxstyle="round,pad=0.30", lw=0.8)
ARROW = dict(lw=1.5, arrowstyle="->", shrinkA=2, shrinkB=2)        # 'lw' valid in arrowprops
fold_colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd"]
OCEAN_FILL = "#eef3f8"; LAND_TINT = "#efe7d8"
H1_RGB = (0.902, 0.380, 0.004)   # #e66101
H2_RGB = (0.482, 0.322, 0.651)   # #7B52A6
EAST = [(42.5,15),(41.7,12.8),(41.2,11.7),(40.2,10.2),(39.2,8.7),(38.4,7.2),
        (37.4,5.6),(36.8,4.2),(36.4,2.2),(36.2,0.6),(36.1,-0.9),(36.2,-2.6),(36.4,-4.2),(36.6,-5)]
SEG_LABELS = [("Afar",41.6,12.8,0),("MER",39.0,8.8,70),("Kenya Rift",36.8,0.2,0),("Albertine",31.6,1.6,0)]
d_plot  = np.ma.masked_where(~valid, d_site)
dv_plot = np.ma.masked_invalid(dist_volc)

def style_map(ax):
    ax.set_xlim(LON_MIN,LON_MAX); ax.set_ylim(LAT_SOUTH,LAT_NORTH)
    ax.set_xticks(np.arange(30,46,5)); ax.set_yticks(np.arange(-5,16,5))
    ax.tick_params(labelsize=TICK, direction="in")
    ax.set_xlabel("Longitude (°E)", fontsize=LAB, labelpad=8)
    ax.set_ylabel("Latitude (°N)",  fontsize=LAB, labelpad=8)
    ax.set_box_aspect(1); ax.set_facecolor(OCEAN_FILL)

def overlay_rgba(ax, mask, rgb, alpha=0.30):
    rgba = np.zeros((H, W, 4), float)
    rgba[...,0]=rgb[0]; rgba[...,1]=rgb[1]; rgba[...,2]=rgb[2]
    rgba[...,3]=np.where(mask & valid, alpha, 0.0)
    ax.imshow(rgba, extent=[LON_MIN,LON_MAX,LAT_SOUTH,LAT_NORTH], origin="upper",
              interpolation="nearest", zorder=1)

def base_map(ax, cores=True):
    ax.contourf(lonc, latc, land.astype(float), levels=[0.5,1.5], colors=[LAND_TINT], zorder=0)
    if cores:
        ax.contourf(lonc, latc, d_plot, levels=[0, POS_R], colors="#2ca02c", alpha=0.55, zorder=2)
        ax.contour (lonc, latc, d_plot, levels=[POS_R],  colors="#1a7a1a", lw=1.6, zorder=2.1)
    ax.contour(lonc, latc, land.astype(float), levels=[0.5], colors="#1b2733", lw=1.3, zorder=6)
    rx, ry = zip(*EAST); ax.plot(rx, ry, "r-", lw=2.0, alpha=0.85, zorder=5)
    for nm,lo,la,rot in SEG_LABELS:
        ax.text(lo, la, nm, fontsize=ANN-2, fontweight="bold", color="#7a1f1f",
                ha="center", va="center", rotation=rot, zorder=7,
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    ax.scatter(lon_s, lat_s, marker="*", s=120, c="white", edgecolors="black", lw=1.0, zorder=8)

def sampled_dots(ax, idx, z=3):
    ax.scatter(LG.ravel()[idx], BG.ravel()[idx], s=11, c="#1f77b4", alpha=0.65, zorder=z)

def scalebar(ax, km=400, lat=-4.4, lon0=30.6):
    dx = km/(111.32*np.cos(np.radians(lat)))
    ax.plot([lon0, lon0+dx],[lat,lat], color="black", lw=3.0, zorder=9)
    ax.text(lon0+dx/2, lat+0.5, f"{km} km", ha="center", fontsize=ANN-3, bbox=CHIP, zorder=9)

# ============================ 8. FIGURE  (2 x 3: a,b,c / d,e,f)  -- wider, more wspace ====
fig, axs = plt.subplots(2, 3, figsize=(23.5, 14.2),
                        gridspec_kw={"width_ratios":[1.02,0.99,0.99],"height_ratios":[1.16,1.00]})
fig.patch.set_facecolor("white")

# ---- (a) conceptual ----
ax = axs[0,0]; ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor("white")
ax.add_patch(Circle((0,0), EXCL_R, fc="#eeeeee", ec="#888888", ls="--", lw=2.0, zorder=1))
ax.add_patch(Wedge((0,0), 20.0, 0, 360, width=20.0-POS_R, fc="none", ec="#e66101",
                   hatch="//", lw=1.2, alpha=0.9, zorder=2))
ax.add_patch(Circle((0,0), 10.0, fc="none", ec="#2196F3", ls=":", lw=1.8, zorder=3))
ax.add_patch(Circle((0,0), POS_R, fc="#b7e4b7", ec="#2ca02c", lw=2.4, zorder=4))
ax.plot(0,0,"*", ms=28, mfc="white", mec="black", mew=1.5, zorder=6)
rd = np.random.default_rng(7)
th = rd.uniform(0,2*np.pi,190); rr = rd.uniform(43,60,190)
ax.scatter(rr*np.cos(th), rr*np.sin(th), s=13, c="#1f77b4", alpha=0.7, zorder=4)
ax.annotate(f"Positive core\n≤ {POS_R:g} km", xy=(3.8,3.8), xytext=(48,46), fontsize=ANN,
            fontweight="bold", color="#1a7a1a", arrowprops=dict(**ARROW,color="#2ca02c"))
ax.annotate("10 km former core", xy=(7.5,0.0), xytext=(58,4), fontsize=ANN-2, color="#1565C0",
            arrowprops=dict(**ARROW,color="#2196F3"))
ax.annotate(f"Excluded {POS_R:g}–40 km\n(= H1 hard background)", xy=(27,-27), xytext=(46,-66),
            fontsize=ANN-1, color="#b35c00", fontweight="bold", arrowprops=dict(**ARROW,color="#e66101"))
ax.annotate("Background ≥ 40 km\n(= E adopted; H2 = also ≤100 km\nof a volcano)", xy=(-30,40),
            xytext=(-122,72), fontsize=ANN-1, fontweight="bold", color="#1f77b4",
            arrowprops=dict(**ARROW,color="#1f77b4"))
ax.annotate("Sensitivity sweep\n5.5–20 km (Sec. 2.8)", xy=(-13,-8), xytext=(-122,-40),
            fontsize=ANN-1, color="#444444", arrowprops=dict(**ARROW,color="#888888"))
ax.plot([-70,-30],[-84,-84], color="black", lw=3.0); ax.text(-50,-78,"40 km", ha="center", fontsize=ANN-1)
ax.set_xlim(-130,130); ax.set_ylim(-100,104)
ax.set_title("(a) Presence–background label design", fontsize=TITC, fontweight="bold", pad=10)

# ---- (b) realized E map ----
ax = axs[0,1]; style_map(ax); base_map(ax)
ax.contour(lonc, latc, d_plot, levels=[EXCL_R], colors="#888888", ls="--", lw=1.7, zorder=4)
sampled_dots(ax, bg_E); scalebar(ax)
ax.text(0.03,0.97, f"Adopted design E\nPositive ≤ {POS_R:g} km: {n_pos} (weight {pos_weight:.1f})\n"
        f"Background ≥ {EXCL_R:g} km: {n_bg} (1:{BG_RATIO})\nEligible E pool: {n_E:,}\n"
        f"Modelling pool: {n_pool:,}\nmean dist_volc of bg ≈ {mdv_E:.0f} km",
        transform=ax.transAxes, fontsize=ANN-3, va="top", ha="left", bbox=CHIP, zorder=10)
ax.annotate("40 km limit", xy=(37.2,-0.6), xytext=(39.4,1.0), fontsize=ANN-3, color="#333333",
            bbox=CHIP, arrowprops=dict(**ARROW,color="#666666"), zorder=10)
ax.set_title("(b) Adopted design E (1:4)", fontsize=TITM, fontweight="bold", pad=10)

# ---- (c) H1 difficult map ----
ax = axs[0,2]; style_map(ax)
overlay_rgba(ax, H1_mask, H1_RGB, alpha=0.32); base_map(ax)
ax.contour(lonc, latc, d_plot, levels=[EXCL_R], colors="#888888", ls="--", lw=1.5, zorder=4)
sampled_dots(ax, bg_H1); scalebar(ax)
ax.text(0.03,0.97, f"Difficult design H1\nbackground = {POS_R:g}–{EXCL_R:g} km annulus\n"
        f"(the E-excluded ring)\nEligible H1 pool: {n_H1:,}\nSampled: {n_H1s} (1:{BG_RATIO})\n"
        f"mean dist_volc of bg ≈ {mdv_H1:.0f} km",
        transform=ax.transAxes, fontsize=ANN-3, va="top", ha="left", bbox=CHIP, zorder=10)
ax.annotate("H1 annulus\n(never trained\nor tested in E)", xy=(38.6,6.4), xytext=(40.6,8.2),
            fontsize=ANN-3, fontweight="bold", color="#b35c00", bbox=CHIP,
            arrowprops=dict(**ARROW,color="#e66101"), zorder=10)
ax.set_title("(c) Difficult design H1", fontsize=TITM, fontweight="bold", pad=10)

# ---- (d) H2 difficult map ----
ax = axs[1,0]; style_map(ax)
overlay_rgba(ax, H2_mask, H2_RGB, alpha=0.32); base_map(ax)
ax.contour(lonc, latc, d_plot,  levels=[EXCL_R],      colors="#888888", ls="--",  lw=1.5, zorder=4)
ax.contour(lonc, latc, dv_plot, levels=[CORRIDOR_KM], colors="#5e3f86", ls="-.", lw=1.8, zorder=4.1)
sampled_dots(ax, bg_H2); scalebar(ax)
ax.text(0.03,0.97, f"Difficult design H2\nbg = ≥{EXCL_R:g} km AND ≤{CORRIDOR_KM:g} km\n"
        f"of a Holocene volcano\nEligible H2 pool: {n_H2:,}\nSampled: {n_H2s} (1:{BG_RATIO})\n"
        f"mean dist_volc of bg ≈ {mdv_H2:.0f} km",
        transform=ax.transAxes, fontsize=ANN-3, va="top", ha="left", bbox=CHIP, zorder=10)
ax.annotate(f"{CORRIDOR_KM:g} km volcano\ncontour (corridor edge)", xy=(39.4,2.2), xytext=(40.8,-1.2),
            fontsize=ANN-3, fontweight="bold", color="#5e3f86", bbox=CHIP,
            arrowprops=dict(**ARROW,color="#7B52A6"), zorder=10)
ax.set_title("(d) Difficult design H2", fontsize=TITM, fontweight="bold", pad=10)

# ---- (e) composition ----
ax = axs[1,1]
y = np.array([7,6,5,4]); ax.barh(y, set_counts, color="#4C72B0", edgecolor="black", lw=1.2, height=0.7)
y2= np.array([2,1,0]);   ax.barh(y2, mat_counts, color="#D19A34", edgecolor="black", lw=1.2, height=0.7)
for yy,v in list(zip(y,set_counts))+list(zip(y2,mat_counts)):
    ax.text(v+0.25, yy, f"{v} ({v/n_sites*100:.0f}%)", va="center", fontsize=ANN-1, fontweight="bold")
ax.set_yticks(list(y)+list(y2)); ax.set_yticklabels(set_order+mat_order, fontsize=ANN-1)
ax.set_ylim(-0.8,8.6); ax.set_xlim(0, max(max(set_counts),max(mat_counts))+3.0)
ax.text(0.3,7.9,"Tectonic setting", fontsize=ANN, fontweight="bold")
ax.text(0.3,2.9,"Exploration maturity", fontsize=ANN, fontweight="bold")
ax.text(0.98,0.97, f"n = {n_sites} sites\n{len(set_order)} settings · {len(mat_order)} maturity",
        transform=ax.transAxes, ha="right", va="top", fontsize=ANN-2, bbox=CHIP)
ax.set_xlabel("Number of sites", fontsize=LAB, labelpad=8); ax.tick_params(labelsize=TICK)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
ax.set_title("(e) Training-set composition", fontsize=TITC, fontweight="bold", pad=10)

# ---- (f) fold balance ----
ax = axs[1,2]; xf = np.arange(5)
ax.bar(xf, cnt, color=fold_colors, edgecolor="black", lw=1.2, width=0.7)
for xv,v in zip(xf,cnt): ax.text(xv, v+0.16, str(v), ha="center", fontsize=ANN-1, fontweight="bold")
ax.set_ylim(0, cnt.max()+3.0); ax.set_xticks(xf); ax.set_xticklabels([f"F{k+1}" for k in range(5)], fontsize=TICK)
ax.set_xlabel(f"Spatial fold (contiguous 5° blocks, k = 5; Sec. 2.4)\nAdopted sample: {n_pos} pos : {n_bg} bg (1:{BG_RATIO})",
              fontsize=LAB-2, labelpad=8)
ax.set_ylabel("Geothermal sites per fold", fontsize=LAB, labelpad=8); ax.tick_params(labelsize=TICK)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
ax.text(0.03,0.97, f"Held-out segment tests (k = 5)\nFold site-counts: {cnt.tolist()}",
        transform=ax.transAxes, va="top", ha="left", fontsize=ANN-2, fontweight="bold",
        color="#8B0000", bbox=CHIP, zorder=9)
ax.set_title("(f) Spatial-fold balance (k = 5)", fontsize=TITC, fontweight="bold", pad=10)

plt.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.075, wspace=0.28, hspace=0.30)
out_png = os.path.join(OUT, "Fig2_LabelDesign_v7.png")
out_pdf = os.path.join(OUT, "Fig2_LabelDesign_v7.pdf")
plt.savefig(out_png, dpi=600, bbox_inches="tight", facecolor="white")
plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
if matplotlib.get_backend().lower() not in ("agg","pdf","svg"): plt.show()
plt.close(fig)

# ============================ 9. ledger + JSON + caption (UNCHANGED from v6) ============================
ledger = {"full_grid":H*W,"onshore_land":n_land,"finite13_only":int(finite13.sum()),
          "modelling_pool":n_pool,"E_pool_gt40km":n_E,"H1_pool_annulus":n_H1,"H2_pool_corridor":n_H2,
          "n_pos":n_pos,"n_bg":n_bg,"pos_effective_weight":round(pos_weight,3),"n_sites":n_sites,
          "fold_sites_per_fold":cnt.tolist(),"mask_source":mask_src,
          "mean_dist_volc_bg_km":{"E":round(mdv_E,1),"H1":round(mdv_H1,1),"H2":round(mdv_H2,1)},
          "checks":{"pos_ok":bool(n_pos==EXPECTED_POS),"effw_ok":bool(abs(pos_weight-EXPECTED_EFFW)<0.05),
                    "bg_ok":bool(n_bg==EXPECTED_BG),"folds_ok":bool(cnt.tolist()==EXPECTED_FOLD_SITES)}}
json.dump(ledger, open(os.path.join(OUT,"Fig2_ledger.json"),"w"), indent=2)
print("\n================ A1 LEDGER (paste into Sec. 2.4 / 2.7) ================")
for k,v in ledger.items():
    if k!="checks": print(f"  {k:22s}: {v}")
print(f"  checks                : {ledger['checks']}")
print("\n================ PASTE-READY FIG. 2 CAPTION ================")
print("Fig. 2 Presence–background label design, the A2 difficult-negative designs, training-set "
      "composition and spatial-fold balance. (a) Conceptual scheme: positive core ≤ 5.5 km, excluded "
      "5.5–40 km annulus, background ≥ 40 km; the 10 km former core and the 5.5–20 km sensitivity sweep "
      "(Sec. 2.8) mark the label-geometry stress tests. (b) Realized adopted sampling E: 108 positive "
      f"cells (effective weight {pos_weight:.1f} = {n_sites} sites) and 432 background cells drawn 1:{BG_RATIO} "
      f"without replacement from the {n_E:,} eligible cells (> 40 km) inside the {n_pool:,}-cell modelling pool "
      "(onshore land & all thirteen predictors finite); blue dots are the exact training cells used in "
      f"Figs. 9/12/13/14/15 (mean volcano distance of the drawn background ≈ {mdv_E:.0f} km). (c) A2 "
      f"difficult-negative design H1: background drawn from the previously excluded {POS_R:g}–{EXCL_R:g} km "
      f"near-field annulus (orange; eligible pool {n_H1:,}, sampled {n_H1s}; mean volcano distance ≈ {mdv_H1:.0f} km). "
      f"(d) A2 difficult-negative design H2: background drawn from cells ≥ {EXCL_R:g} km from any site but ≤ "
      f"{CORRIDOR_KM:g} km of a Holocene volcano, i.e. inside the active corridor (purple; eligible pool {n_H2:,}, "
      f"sampled {n_H2s}; mean volcano distance ≈ {mdv_H2:.0f} km; purple dash-dot = 100 km volcano contour). "
      f"(e) Training-set composition by tectonic setting and exploration maturity (n = {n_sites}). "
      f"(f) Sites per contiguous 5° spatial fold (F1–F5 = {cnt.tolist()}). H1 and H2 hold the positives, folds, "
      "per-site weights and hyperparameters fixed and are unlabelled rather than confirmed barren, so they are "
      "conservative stress tests that may contain undiscovered systems.")
print(f"\nSaved: {out_png}\n       {out_pdf}\n       {os.path.join(OUT,'Fig2_ledger.json')}")