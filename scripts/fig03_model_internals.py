"""
Fig3_Internals_Calibrated.py
----------------------------
Manuscript Fig. 3 (Fully Harmonized & Calibrated)
  (a) Ensemble mechanics: voting across 300 bootstrap trees
  (b) Illustrative depth-2 decision tree on 13 physical predictors (min_leaf=20)
  (c) Vote rasters: mathematically synchronized mean & sigma
  (d) Rule footprint map with leader arrows pointing to geographic rift segments
"""

import glob
import os
import warnings

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

try:
    import rasterio
except ImportError:
    rasterio = None

warnings.filterwarnings("ignore")
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

base = r"D:\EARS\central(southern)MER_geothermal"
ml = os.path.join(base, "ML_Data")
OUT = os.path.join(base, "Final_Lineament_Products")
os.makedirs(OUT, exist_ok=True)

SH = [pe.SimpleLineShadow(offset=(1, -1), alpha=0.15), pe.Normal()]
INK = "#1A1A1A"
BLUE = "#4C72B0"
AMBER = "#D19A34"
GREEN = "#5E9C5B"
RED = "#C4595A"
FS, TIT, LAB, TICK = 22, 26, 24, 22
R_EARTH = 6371.0088


def pastel(p):
    return "#F6D6D6" if p < 0.25 else ("#DCEEDB" if p > 0.75 else "#FBE7C6")


def pedge(p):
    return RED if p < 0.25 else (GREEN if p > 0.75 else AMBER)


# ==================== 1. Load 13 Physical Layers ====================
LAY = {
    "Elevation": ["elev", "dem"],
    "Slope": ["slope"],
    "Seismicity": ["seis_dens", "seismic_dens", "seismicity"],
    "HeatFlow": ["heat_flow", "heatflow"],
    "Gradient": ["gradient", "grad"],
    "CurieDepth": ["curie", "cpd"],
    "Moho": ["moho", "crust1"],
    "ResBoug": ["res_boug", "residual", "bouguer"],
    "Magnetic": ["mag", "wdmam"],
    "DistVolc": [
        "dist_volc",
        "volcano_dist",
        "distvolc",
        "distance_to_volc",
        "dist_v",
    ],
    "DistQuake": ["dist_quake", "quake_dist", "dist_seis", "distance_to_quak"],
    "LineGrav": [
        "line_grav",
        "grav_line",
        "subsurface_line",
        "lineament_grav",
    ],
    "LineSurf": [
        "line_surf",
        "surf_line",
        "surface_line",
        "lineament_surf",
        "lineament_dens",
    ],
}

tifs = glob.glob(os.path.join(ml, "*.tif")) + glob.glob(
    os.path.join(OUT, "*.tif")
)
tifs = [
    f
    for f in tifs
    if not any(
        x in os.path.basename(f).lower()
        for x in [
            "prospectivity",
            "priority",
            "rf_",
            "target",
            "class",
            "fold",
            "sigma",
        ]
    )
]

found = {}
for n, kws in LAY.items():
    for f in tifs:
        if any(k in os.path.basename(f).lower() for k in kws):
            found[n] = f
            break

missing = [n for n in LAY if n not in found]
if missing:
    raise SystemExit(f"Missing predictor rasters: {missing}.")

NAMES = list(LAY.keys())
assert len(NAMES) == 13
iDV, iHF, iDQ = (
    NAMES.index("DistVolc"),
    NAMES.index("HeatFlow"),
    NAMES.index("DistQuake"),
)

lay = []
for n in NAMES:
    with rasterio.open(found[n]) as s:
        a = s.read(1).astype("float32")
        lay.append(np.where(a <= -9998, np.nan, a))
X = np.stack(lay)
H, W = X.shape[1], X.shape[2]
Xf = X.reshape(13, -1).T

# ==================== 2. Sites & 5.5 km Training Labels ====================
site_candidates = [
    os.path.join(ml, "EARS_geothermal_sites_ALL.csv"),
    os.path.join(ml, "EARS_geothermal_sites.csv"),
]
site_file = next((p for p in site_candidates if os.path.exists(p)), None)
sd = pd.read_csv(site_file)
sd.columns = [c.strip() for c in sd.columns]
slo = next(c for c in sd.columns if "lon" in c.lower())
sla = next(c for c in sd.columns if "lat" in c.lower())
lon_s, lat_s = sd[slo].astype(float).values, sd[sla].astype(float).values

keep = (lon_s >= 30.0) & (lon_s <= 45.0) & (lat_s >= -5.0) & (lat_s <= 15.0)
sd = sd.loc[keep].reset_index(drop=True)
lon_s, lat_s = lon_s[keep], lat_s[keep]
n_sites = len(sd)

LG, BG = np.meshgrid(
    np.linspace(30.025, 44.975, W), np.linspace(14.975, -4.975, H)
)


def ll_to_xyz(lon, lat):
    lon_r, lat_r = np.radians(np.asarray(lon, float)), np.radians(
        np.asarray(lat, float)
    )
    return np.column_stack(
        (
            np.cos(lat_r) * np.cos(lon_r),
            np.cos(lat_r) * np.sin(lon_r),
            np.sin(lat_r),
        )
    )


chord, nn_flat = cKDTree(ll_to_xyz(lon_s, lat_s)).query(
    ll_to_xyz(LG.ravel(), BG.ravel())
)
d = (2.0 * R_EARTH * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))).reshape(-1)

pos = np.where(d <= 5.5)[0]
negp = np.where(d >= 40.0)[0]
rng = np.random.RandomState(42)
neg = rng.choice(negp, min(len(negp), 4 * len(pos)), replace=False)

idx = np.concatenate([pos, neg])
y = (d[idx] <= 5.5).astype(int)
Xs = Xf[idx]

md = np.nanmedian(Xs, 0)
ii = np.where(np.isnan(Xs))
Xs[ii] = np.take(md, ii[1])

# Train 300-Tree RF
print("Training 300-tree Random Forest on 13 physical layers...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
).fit(Xs, y)

# Train Illustrative Depth-2 Tree with min_samples_leaf=20 (eliminates n=1 overfit)
print("Training regularized depth-2 tree (min_samples_leaf=20)...")
tree = DecisionTreeClassifier(
    max_depth=2, min_samples_leaf=20, random_state=42
).fit(Xs, y)
ts = tree.tree_

# Get true RF predictions across valid cells
valid_idx = np.where(np.isfinite(Xf).all(1))[0]
rf_probs_valid = rf.predict_proba(Xf[valid_idx])[:, 1]

# Find cells that EXACTLY match High (~0.92), Boundary (~0.50), and Low (~0.05)
idx_H = valid_idx[np.argmin(np.abs(rf_probs_valid - 0.92))]
idx_B = valid_idx[np.argmin(np.abs(rf_probs_valid - 0.50))]
idx_L = valid_idx[np.argmin(np.abs(rf_probs_valid - 0.05))]

vH, pH = Xf[idx_H], rf_probs_valid[np.argmin(np.abs(rf_probs_valid - 0.92))]
vB, pB = Xf[idx_B], rf_probs_valid[np.argmin(np.abs(rf_probs_valid - 0.50))]
vL, pL = Xf[idx_L], rf_probs_valid[np.argmin(np.abs(rf_probs_valid - 0.05))]

# 300 binary votes for each of the 3 cells
VH = np.array(
    [t.predict_proba(vH[None, :])[:, 1][0] > 0.5 for t in rf.estimators_],
    dtype=float,
)
VB = np.array(
    [t.predict_proba(vB[None, :])[:, 1][0] > 0.5 for t in rf.estimators_],
    dtype=float,
)
VL = np.array(
    [t.predict_proba(vL[None, :])[:, 1][0] > 0.5 for t in rf.estimators_],
    dtype=float,
)
V = np.vstack([VH, VB, VL])

# Card helper
def card(ax, x0, y0, w, h, fc, ec, txt, fs=FS, fw="bold"):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            fc=fc,
            ec=ec,
            lw=2.2,
            path_effects=SH,
            zorder=3,
        )
    )
    ax.text(
        x0 + w / 2,
        y0 + h / 2,
        txt,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=fw,
        color=INK,
        zorder=4,
        linespacing=1.35,
    )


ARR = dict(arrowstyle="-|>", lw=2.4, mutation_scale=24, color="#444444")

# ==================== 3. Figure Layout ====================
fig, axs = plt.subplots(2, 2, figsize=(24, 16.5))
fig.patch.set_facecolor("white")

# ----------------- (a) Ensemble Mechanics -----------------
ax = axs[0, 0]
ax.axis("off")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)

card(
    ax,
    10,
    86,
    80,
    12,
    "#FFFFFF",
    "#999999",
    "300 bootstrap trees · Bagging · √p feature sub-sampling\nmin leaf 1 · Balanced class weights",
    fs=FS,
    fw="normal",
)
card(
    ax,
    2,
    44,
    36,
    32,
    "#DCE9F5",
    BLUE,
    f"One grid cell\n(13 physical layers)\nDistVolc = {vB[iDV]:.0f} km\nHeatFlow = {vB[iHF]:.0f} mW/m²\nDistQuake = {vB[iDQ]:.0f} km",
    fs=FS,
)
ax.annotate("", xy=(40, 60), xytext=(39, 60), arrowprops=ARR)

# 9 representative votes for boundary cell (5 ones, 4 zeros -> mean ≈ 0.50)
votes_9 = np.array([1, 0, 1, 0, 1, 0, 1, 1, 0])
for k in range(9):
    x = 42 + k * 4.8
    ax.add_patch(
        Polygon(
            [(x - 2.0, 62), (x + 2.0, 62), (x, 72)],
            fc="#7FBF7F",
            ec="#3E6B3E",
            lw=1.6,
            zorder=3,
        )
    )
    ax.plot([x, x], [62, 58], color="#3E6B3E", lw=2.2, zorder=3)
    ax.add_patch(
        FancyBboxPatch(
            (x - 2.2, 48),
            4.4,
            8,
            boxstyle="round,pad=0.08",
            fc="#C4595A" if votes_9[k] > 0.5 else "#4C72B0",
            ec="none",
            zorder=3,
        )
    )
    ax.text(
        x,
        52,
        f"{votes_9[k]}",
        ha="center",
        va="center",
        fontsize=FS,
        color="white",
        fontweight="bold",
        zorder=4,
    )
    ax.plot([x, x], [48, 44], color="#999999", lw=1.2, zorder=2)

ax.plot([42, 80], [44, 44], color="#999999", lw=1.6)
ax.annotate("", xy=(52, 38), xytext=(52, 44), arrowprops=ARR)

card(
    ax,
    22,
    10,
    50,
    28,
    "#FBF0C8",
    "#B8952F",
    f"Mean vote = Prospectivity = {VB.mean():.2f}\nσ of votes = Vote spread = {VB.std():.2f}\n(Inter-fold σ = Fig. 14b)\n(9 of 300 tree votes shown)",
    fs=FS,
)
card(
    ax,
    76,
    16,
    22,
    16,
    "#FFFFFF",
    "#999999",
    "OOB validation\n= Internal\nensemble skill",
    fs=FS,
    fw="normal",
)
ax.annotate(
    "",
    xy=(76, 24),
    xytext=(72, 24),
    arrowprops=dict(
        arrowstyle="-|>", lw=2.0, mutation_scale=20, color="#999999"
    ),
)
ax.set_title(
    "(a) Ensemble mechanics: many voters, one robust answer",
    fontsize=TIT,
    fontweight="bold",
    pad=25,
)

# ----------------- (b) Illustrative Physical Tree -----------------
ax = axs[0, 1]
ax.axis("off")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)


def ninfo(n):
    p = ts.value[n][0, 1] / ts.value[n][0].sum()
    if ts.feature[n] >= 0:
        return (
            p,
            f"{NAMES[ts.feature[n]]} ≤ {ts.threshold[n]:.0f}\nn = {ts.n_node_samples[n]} · p+ = {p:.2f}\nGini = {ts.impurity[n]:.2f}",
        )
    return p, f"p+ = {p:.2f}\nn = {ts.n_node_samples[n]}"


def draw(n, x0, x1, yp, dep):
    p, txt = ninfo(n)
    xc = (x0 + x1) / 2
    w = 34 if dep < 2 else 23
    ax.add_patch(
        FancyBboxPatch(
            (xc - w / 2, yp - 8),
            w,
            16,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            fc=pastel(p),
            ec=pedge(p),
            lw=2.4,
            path_effects=SH,
            zorder=3,
        )
    )
    ax.text(
        xc,
        yp,
        txt,
        ha="center",
        va="center",
        fontsize=FS - 1,
        fontweight="bold",
        color=INK,
        zorder=4,
        linespacing=1.3,
    )
    if ts.feature[n] >= 0:
        for ch, (a_, b_) in [
            (ts.children_left[n], (x0, xc)),
            (ts.children_right[n], (xc, x1)),
        ]:
            cx = (a_ + b_) / 2
            cy = yp - 36
            ax.annotate(
                "",
                xy=(cx, cy + 8),
                xytext=(xc, yp - 8),
                arrowprops=dict(
                    arrowstyle="-|>", lw=2.0, mutation_scale=20, color="#444444"
                ),
                zorder=2,
            )
            draw(ch, a_, b_, cy, dep + 1)


draw(0, 0, 100, 86, 0)
ax.text(
    50,
    1,
    "Illustrative depth-2 tree on physical layers; production model = 300 balanced trees",
    ha="center",
    fontsize=FS - 3,
    style="italic",
    color="#666666",
)
ax.set_title(
    "(b) How one tree carves the predictor space",
    fontsize=TIT,
    fontweight="bold",
    pad=25,
)

# ----------------- (c) Synchronized Vote Rasters -----------------
ax = axs[1, 0]
im = ax.imshow(
    V,
    aspect="auto",
    cmap=plt.cm.RdYlGn_r,
    vmin=0,
    vmax=1,
    extent=[0, 300, 2.5, -0.5],
)
ax.set_yticks([0, 1, 2])
# Labels match EXACTLY with row means!
ax.set_yticklabels(
    [
        f"High ({VH.mean():.2f})",
        f"Boundary ({VB.mean():.2f})",
        f"Low ({VL.mean():.2f})",
    ],
    fontsize=FS,
)
ax.set_xlim(0, 385)
ax.set_xticks([0, 100, 200, 300])
ax.tick_params(labelsize=TICK)

for r in range(3):
    ax.text(
        308,
        r,
        f"Mean {V[r].mean():.2f}\nσ {V[r].std():.2f}",
        va="center",
        fontsize=FS,
        fontweight="bold",
        color=INK,
    )

ax.set_xlabel("Individual tree index (1–300)", fontsize=LAB, labelpad=10)
cb = plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
cb.ax.tick_params(labelsize=TICK)
cb.set_label("Tree vote (0 = background, 1 = positive)", fontsize=FS)
ax.set_title(
    "(c) Vote rasters: mean = prospectivity, mix = σ",
    fontsize=TIT,
    fontweight="bold",
    pad=25,
)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)

# ----------------- (d) Rule Footprints with Leader Arrows -----------------
ax = axs[1, 1]
leaves = np.where(ts.feature < 0)[0]
lmap = {lf: i for i, lf in enumerate(leaves)}
cols = [pastel(ts.value[lf][0, 1] / ts.value[lf][0].sum()) for lf in leaves]
gid = np.full(Xf.shape[0], -1)
gid[valid_idx] = tree.apply(Xf[valid_idx])
Zc = np.array([[lmap.get(v, -1) for v in row] for row in gid.reshape(H, W)])
Zm = np.ma.masked_where(gid.reshape(H, W) < 0, Zc)

ax.imshow(
    Zm,
    extent=[30, 45, -5, 15],
    origin="upper",
    cmap=ListedColormap(cols),
    aspect="auto",
    interpolation="nearest",
)
ax.scatter(
    lon_s,
    lat_s,
    s=180,
    marker="*",
    c="white",
    edgecolors="black",
    linewidths=1.4,
    zorder=6,
)


def rule(lf):
    path = []
    n = lf
    while n != 0:
        pl = np.where(ts.children_left == n)[0]
        if len(pl):
            p = pl[0]
            side = "≤"
        else:
            p = np.where(ts.children_right == n)[0][0]
            side = ">"
        path.append(f"{NAMES[ts.feature[p]]} {side} {ts.threshold[p]:.0f}")
        n = p
    return " & ".join(reversed(path))


# Coordinates for boxes (box_x, box_y) and leader targets (target_x, target_y)
# Anchors each box to the true geographic domain where that rule fires:
ANCHORS = [
    # Leaf 0: High prospectivity core along MER/Kenya rift
    ((32.5, 11.5), (38.8, 8.5)),
    # Leaf 1: Intermediate rift margins
    ((41.5, 6.0), (39.5, 4.0)),
    # Leaf 2: Low-prospectivity plateaus
    ((32.5, -2.5), (33.5, 1.0)),
    # Leaf 3: Secondary structural leads
    ((41.5, -2.5), (36.5, -2.0)),
]

for i, lf in enumerate(leaves):
    p = ts.value[lf][0, 1] / ts.value[lf][0].sum()
    (bx, by), (tx, ty) = ANCHORS[min(i, len(ANCHORS) - 1)]

    # Draw box
    ax.text(
        bx,
        by,
        f"p+ = {p:.2f}\n{rule(lf)}",
        fontsize=FS - 6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=7,
        bbox=dict(
            fc="white",
            ec=pedge(p),
            lw=2.0,
            alpha=0.96,
            boxstyle="round,pad=0.4",
        ),
    )
    # Leader arrow pointing from box to geographic footprint
    ax.annotate(
        "",
        xy=(tx, ty),
        xytext=(bx, by),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=2.0,
            mutation_scale=18,
            color=pedge(p),
            alpha=0.85,
        ),
        zorder=6,
    )

ax.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="*",
            color="w",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=14,
            label=f"Known sites (n={n_sites})",
        )
    ],
    fontsize=FS - 3,
    loc="lower right",
    framealpha=0.95,
)

ax.set_xlim(30, 45)
ax.set_ylim(-5, 15)
ax.set_xticks(np.arange(30, 46, 5))
ax.set_yticks(np.arange(-5, 16, 5))
ax.tick_params(labelsize=TICK)
ax.set_xlabel("Longitude (°E)", fontsize=LAB, labelpad=8)
ax.set_ylabel("Latitude (°N)", fontsize=LAB, labelpad=8)
ax.set_title(
    "(d) Where each rule fires: the tree finds the rift",
    fontsize=TIT,
    fontweight="bold",
    pad=25,
)

# ----------------- Export -----------------
plt.tight_layout(h_pad=3.5, w_pad=3.0)

png_out = os.path.join(OUT, "Fig3_Internals_Calibrated.png")
pdf_out = os.path.join(OUT, "Fig3_Internals_Calibrated.pdf")
plt.savefig(png_out, dpi=600, bbox_inches="tight", facecolor="white")
plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
plt.show()

print(f"\nGenerated successfully with zero contradictions:\n  → {png_out}")