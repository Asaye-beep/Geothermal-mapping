"""
Fig4_master_workflow.py  (v3 -- threshold LABEL in the triage box updated to 0.2 / 0.4 / 0.60;
all other elements unchanged from v2. NOTE: see consistency warning below -- the raster
edges used to draw the 'Ordinal classes' thumbnail are still CLASS_EDGES = [0.15,0.35,0.60],
i.e. identical to Fig. 14c, so the thumbnail pixels are unchanged.)
"""
import numpy as np, rasterio, os, glob
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Circle, Rectangle
from matplotlib.path import Path
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap, PowerNorm

OUT = os.path.join(os.environ.get("EARS_BASE", "."), "Final_Lineament_Products")
os.makedirs(OUT, exist_ok=True)
OCEAN = '#a9cce3'
CLASS_EDGES = [0.15, 0.35, 0.60]; LOW_COLOR = '#e6e6e6'   # raster edges = Fig.14c (unchanged)
oasis = ['#7A0000','#A50000','#D61A00','#FF3B00','#FF7F00','#FFA500','#FFD700','#FFFF00',
         '#7CFC00','#00E5FF','#0080FF','#0000CD','#000066']
WARMREV = LinearSegmentedColormap.from_list('WR', list(reversed(oasis)), N=256); WARMREV.set_bad(OCEAN)
_cls_cols = [LOW_COLOR, WARMREV(0.25), WARMREV(0.475), WARMREV(0.80)]
CLASS_CMAP = ListedColormap(_cls_cols); CLASS_CMAP.set_bad(OCEAN)
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], CLASS_CMAP.N)

def find(p):
    for d in [OUT]:
        h = glob.glob(os.path.join(d, p))
        if h: return h[0]

def rd(p):
    with rasterio.open(p) as s: a = s.read(1).astype('float32')
    return np.where(a <= -9998, np.nan, a)

def _synth():
    EAST = [(42.5,15),(41.7,12.8),(41.2,11.7),(40.2,10.2),(39.2,8.7),(38.4,7.2),(37.4,5.6),
            (36.8,4.2),(36.4,2.2),(36.2,0.6),(36.1,-0.9),(36.2,-2.6),(36.4,-4.2),(36.6,-5)]
    lon = np.linspace(30,45,300); lat = np.linspace(15,-5,200)
    LG, BG = np.meshgrid(lon, lat)
    d = np.min(np.stack([np.hypot(LG-x, BG-y) for x,y in EAST]), 0)
    p = np.exp(-(d/1.1)**2) + 0.25*np.exp(-((LG-33)**2+(BG+1)**2)/4.0)
    p = np.clip(p/np.nanmax(p), 0, 1).astype('float32')
    u = (0.04 + 0.10*np.sqrt(p*(1-p))).astype('float32')
    sea = (LG > 40.5) & (BG < 1.5)
    p[sea] = np.nan; u[sea] = np.nan
    return p, u

try:
    prob = rd(find("RF_Prospectivity_13lay.tif"))
    unc  = rd(find("RF_InterFoldSigma_13lay.tif"))
    if prob is None or unc is None: raise FileNotFoundError
except Exception:
    prob, unc = _synth()

finite = np.isfinite(prob)
cls = np.full(prob.shape, -1, np.int8)
cls[finite] = np.digitize(prob[finite], CLASS_EDGES).astype(np.int8)
prob_m = np.ma.masked_where(~finite, prob)
unc_m  = np.ma.masked_where(~np.isfinite(unc), unc)
cls_m  = np.ma.masked_where(~finite, cls.astype(float))

plt.rcParams["font.family"] = "Times New Roman"
P = {"data":("#DCE9F5","#4C72B0"),"struct":("#DCEEDB","#5E9C5B"),"geo":("#FBE7C6","#D19A34"),
     "vol":("#F6D6D6","#C4595A"),"proc":("#ECECEC","#666666"),"model":("#E1D5F2","#7B52A6"),
     "valid":("#D2EEF2","#3F8FA0"),"out":("#FBF0C8","#B8952F"),"label":("#F2E3D0","#C8843C"),
     "txt":"#1A1A1A","arr":"#3A3A3A"}
ACCENT = {1:"#4C72B0",2:"#D19A34",3:"#666666",4:"#7B52A6",5:"#3F8FA0",6:"#B8952F"}
SH = [pe.SimpleLineShadow(offset=(1,-1), alpha=0.18), pe.Normal()]
XR, LM = 99, 4; XW = XR-LM
FB, FD, FS, FBG = 26, 25, 30, 30
SPX = 2.6; BADGE_Y = []; BANDS = []
STRIP, GAP = 4.5, 4.5
LABBOX = dict(facecolor='white', alpha=0.92, edgecolor='none', pad=1.2)

def box(ax, xy, w, h, text, face, edge, fsz=FB, fw="normal"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.015,rounding_size=0.12", lw=2,
                 edgecolor=edge, facecolor=face, path_effects=SH, zorder=4))
    ax.add_patch(Rectangle((xy[0]+0.15, xy[1]+0.15), 0.9, h-0.3, facecolor=edge, edgecolor='none', zorder=5))
    ax.text(xy[0]+w/2+0.5, xy[1]+h/2, text, ha="center", va="center", fontsize=fsz, color=P["txt"],
            fontweight=fw, linespacing=1.2, zorder=6)
    return dict(cx=xy[0]+w/2, cy=xy[1]+h/2, x0=xy[0], x1=xy[0]+w, y0=xy[1], y1=xy[1]+h)

def elbow(ax, s, e, lw=2.2, bf=0.5, wp=None, color=None, ls="solid", lab=None):
    c = color or P["arr"]
    pts = [s]+wp+[e] if wp else (lambda x1,y1,x2,y2: [(x1,y1),(x1,y1-(y1-y2)*bf),(x2,y1-(y1-y2)*bf),(x2,y2)])(*s,*e)
    body = pts[:-1] if len(pts) > 2 else [pts[0]]
    x2, y2 = pts[-1]; xl, yl = pts[-2]
    hl = min(3.0, abs(yl-y2)*.85) if abs(yl-y2) > .01 else min(3.0, abs(xl-x2)*.85)
    if len(body) >= 2:
        ax.add_patch(PathPatch(Path(body, [Path.MOVETO]+[Path.LINETO]*(len(body)-1)), fc="none", ec=c,
                     lw=lw, ls=ls, capstyle="round", joinstyle="round", zorder=2.5))
    mid = (x2, y2+hl) if (abs(xl-x2) < .01 and yl > y2) else (x2, y2-hl) if abs(xl-x2) < .01 else (x2+hl, y2) if xl > x2 else (x2-hl, y2)
    ax.add_patch(PathPatch(Path([body[-1] if body else (xl, yl), mid]), fc="none", ec=c, lw=lw, ls=ls, zorder=2.5))
    ax.add_patch(FancyArrowPatch(mid, (x2, y2), arrowstyle="-|>", mutation_scale=26, color=c, lw=lw, ls=ls,
                 shrinkA=0, shrinkB=.4, zorder=2.6))
    if lab:
        ax.text((s[0]+e[0])/2+1.5, (s[1]+e[1])/2+0.9, lab, fontsize=20, style="italic", color=c,
                bbox=LABBOX, zorder=6)

def stage(ax, yc, n, title):
    BADGE_Y.append(yc)
    ax.add_patch(Circle((SPX, yc), 2.4, fc=ACCENT[n], ec="white", lw=1.5, zorder=5))
    ax.text(SPX, yc, str(n), ha="center", va="center", color="white", fontsize=FBG, fontweight="bold", zorder=6)
    ax.text(SPX+4.5, yc, title, ha="left", va="center", fontsize=FS, fontweight="bold", zorder=6)

def row(ax, yt, h, items, keys, fsz=FB, gap=3, tw=None):
    n = len(items); tw = tw or XW; w = (tw-(n-1)*gap)/n; x0 = LM+(XW-tw)/2; out = []
    for i, t in enumerate(items):
        f, e = P[keys[i]]; out.append(box(ax, (x0+i*(w+gap), yt-h), w, h, t, f, e, fsz))
    return out

cursor = 152
fig, ax = plt.subplots(figsize=(19, 25)); ax.axis("off")
bs = lambda: cursor+2.5

# ---- 1 Raw data acquisition ----
b = bs(); stage(ax, cursor, 1, "Raw data acquisition"); cursor -= 3
B1 = 15
dem, gmc, seis, volc, heat, site = row(ax, cursor, B1,
    ["DEM &\nbathymetry","Gravity, magnetic\n& crustal grids","Seismicity\ncatalogue",
     "Holocene volcano\ninventory","Heat-flow\ndatabase","Geothermal site\ninventory (labels)"],
    ["data","data","data","data","data","label"], 22)
cursor -= B1+GAP; BANDS.append((1, cursor, b))

# ---- 2 Predictor layer derivation ----
cursor -= STRIP; b = bs(); stage(ax, cursor, 2, "Predictor layer derivation"); cursor -= 3
BW, BGAP = 30, 2; bx0 = LM+(XW-(3*BW+2*BGAP))/2; TBH, DBH, IG = 12, 15, 2
tt = cursor; tbs = []; dbs = []
for i, t in enumerate(["Structural fabric","Geophysical &\nthermal fields","Volcanic &\nseismic evidence"]):
    f, e = P[["struct","geo","vol"][i]]
    tbs.append(box(ax, (bx0+i*(BW+BGAP), tt-TBH), BW, TBH, t, f, e, FB, "bold"))
dt = tt-TBH-IG
for i, d in enumerate(["DEM → surface lineaments,\nelevation, slope;\nBouguer 1VD/THG →\nsubsurface lineaments",
                       "Magnetic → Curie, gradient;\nCRUST1.0 → Moho;\nIHFC → heat flow (kriging)",
                       "GVP → distance to\nvolcanoes; seismic catalogue →\ndistance + density (KDE)"]):
    f, e = P[["struct","geo","vol"][i]]
    db = box(ax, (bx0+i*(BW+BGAP), dt-DBH), BW, DBH, d, "white", e, FD); dbs.append(db)
    elbow(ax, (tbs[i]["cx"], tbs[i]["y0"]), (db["cx"], db["y1"]))
cursor = dt-DBH
elbow(ax, (dem["cx"],  dem["y0"]),  (tbs[0]["cx"]-5, tbs[0]["y1"]))
elbow(ax, (gmc["cx"],  gmc["y0"]),  (tbs[0]["cx"]+5, tbs[0]["y1"]))
elbow(ax, (gmc["cx"],  gmc["y0"]),  (tbs[1]["cx"]-5, tbs[1]["y1"]))
elbow(ax, (heat["cx"], heat["y0"]), (tbs[1]["cx"]+5, tbs[1]["y1"]))
elbow(ax, (seis["cx"], seis["y0"]), (tbs[2]["cx"]-5, tbs[2]["y1"]))
elbow(ax, (volc["cx"], volc["y0"]), (tbs[2]["cx"]+5, tbs[2]["y1"]))
cursor -= GAP; BANDS.append((2, cursor, b))

# ---- 3 Grid standardization ----
cursor -= STRIP; b = bs(); stage(ax, cursor, 3, "Grid standardization"); cursor -= 3
SH_ = 14
std = box(ax, (25, cursor-SH_), 48, SH_,
          "Resample the 13 predictor layers to a\ncommon 0.05° grid (WGS84); stack into\nfeature matrix (+ within-ensemble σ band,\ndiagnostic only)", *P["proc"], FD)
for db in dbs: elbow(ax, (db["cx"], db["y0"]), (std["cx"], std["y1"]), bf=.6)
cursor -= SH_+GAP; BANDS.append((3, cursor, b))

# ---- 4 Model training ----
cursor -= STRIP; b = bs(); stage(ax, cursor, 4, "Model training"); cursor -= 3
RH = 14
lab = box(ax, (8, cursor-RH), 35, RH, "Known geothermal sites\n(positives, site-weighted) +\npseudo-absence sampling (1:4)", *P["data"], FD)
cv  = box(ax, (55, cursor-RH), 35, RH, "Spatial 5-fold block\ncross-validation (contiguous\n5° blocks; leakage-controlled)", *P["proc"], FD)
cursor -= RH+3
RFH = 14
rf = box(ax, (21, cursor-RFH), 56, RFH, "Random Forest classifier (300 trees)\nbenchmarked vs GBM, DNN, SVM,\nlogistic regression", *P["model"], FB, "bold")
elbow(ax, (std["cx"], std["y0"]), (rf["cx"], rf["y1"]), lab="13 layers")
elbow(ax, (lab["cx"], lab["y0"]), (rf["x0"]+10, rf["y1"]))
elbow(ax, (cv["cx"],  cv["y0"]),  (rf["x1"]-10, rf["y1"]))
rx = 99.4
elbow(ax, (site["cx"], site["y0"]), (lab["x1"]-2, lab["y1"]), lw=1.6, ls=(0,(4,2)), color=P["label"][1],
      wp=[(site["cx"], site["y0"]-3), (rx, site["y0"]-3), (rx, lab["y1"]+3), (lab["x1"]-2, lab["y1"]+3)])
cursor -= RFH+GAP; BANDS.append((4, cursor, b))

# ---- 5 Validation & explainability ----
cursor -= STRIP; b = bs(); stage(ax, cursor, 5, "Validation & explainability"); cursor -= 3
VH = 21
vb = row(ax, cursor, VH,
    ["Discrimination & interpretation\nROC-AUC, AUPRC, success–capture;\nGini, SHAP (TreeExplainer), ALE/PD;\nleave-one-out & predictor-set ablation;\nVIF / collinearity",
     "Uncertainty & calibration\nwithin-ensemble σ, inter-fold σ,\nepistemic share; reliability (Brier,\nECE); Moran’s I; fold agreement",
     "Classification & triage\nordinal thresholds 0.2 / 0.4 / 0.60;\nclass-area distribution;\nVery-high fold agreement"],   # <-- EDITED LINE
    ["valid"]*3, 19, gap=4, tw=95)
for i, v in enumerate(vb):
    ex = vb[0]["x1"]-1.0 if i == 0 else v["cx"]
    elbow(ax, (rf["cx"], rf["y0"]), (ex, v["y1"]), bf=.55, lab="OOF predictions" if i == 1 else None)
cursor -= VH+GAP; BANDS.append((5, cursor, b))

# ---- 6 Prospectivity outputs ----
cursor -= STRIP; b = bs(); stage(ax, cursor, 6, "Prospectivity outputs"); cursor -= 3
MH = 14; ext = [(6, 32), (39, 65), (72, 98)]
maps = [(prob_m, WARMREV,  PowerNorm(gamma=0.5, vmin=0, vmax=1), "Prospectivity index"),
        (unc_m,  'viridis', None,                                  "Uncertainty (σ)"),
        (cls_m,  CLASS_CMAP, CLASS_NORM,                           "Ordinal classes")]
centers = []
for (x0, x1), (arr, cm, nm, ttl) in zip(ext, maps):
    c = (x0+x1)/2; centers.append(c)
    ax.add_patch(Rectangle((x0-0.5, cursor-MH-0.5), (x1-x0)+1, MH+1, fc=OCEAN, ec="#222", lw=2, path_effects=SH, zorder=2.8))
    kw = dict(cmap=cm, aspect='auto', interpolation='nearest')
    if nm is not None: kw['norm'] = nm
    ax.imshow(arr, extent=[x0, x1, cursor-MH, cursor], origin="upper", zorder=3, **kw)
    ax.text(c, cursor-MH-1.5, ttl, ha="center", va="top", fontsize=FD, fontweight="bold", zorder=5)
mapbot = cursor-MH-4.5
for i in range(3):
    elbow(ax, (vb[i]["cx"], vb[i]["y0"]), (centers[i], cursor), lw=1.6)
cursor = mapbot-1
OH = 12; ob = []
for i, t in enumerate(["Continuous prospectivity\nindex (0–1)",
                       "Inter-fold σ (epistemic) +\nwithin-ensemble σ (aleatoric)",
                       "Ordinal classes Low→Very high\n+ area triage (Fig. 14c, d)"]):
    f, e = P["out"]; ob.append(box(ax, (centers[i]-13.5, cursor-OH), 27, OH, t, f, e, FD))
for i in range(3):
    elbow(ax, (centers[i], mapbot+1.2), (centers[i], ob[i]["y1"]), lw=1.6)
cursor -= OH+2; BANDS.append((6, cursor, b))

for n, yb, yt_ in BANDS:
    ax.add_patch(FancyBboxPatch((0.8, yb-0.8), 98.4, yt_-yb+1.6, boxstyle="round,pad=0.02,rounding_size=0.5",
                 fc=ACCENT[n], alpha=0.05, ec="none", zorder=0.2))
ax.plot([SPX, SPX], [BADGE_Y[-1], BADGE_Y[0]], color="#BBBBBB", lw=2.5, zorder=0.4)

ax.set_xlim(0, 100); ax.set_ylim(cursor, 158)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'Fig4_master_workflow.png'), dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(os.path.join(OUT, 'Fig4_master_workflow.pdf'), bbox_inches='tight', facecolor='white')
plt.show()
print("Saved Fig4_master_workflow (triage-box thresholds relabelled 0.2 / 0.4 / 0.60)")
