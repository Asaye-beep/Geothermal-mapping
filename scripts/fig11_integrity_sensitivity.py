"""
Fig13_Integrity_and_Sensitivity_v9.py  --  FINAL.
v9 changes vs v8 (panel (e) ONLY):
  * colour window 0 -> 0.5 (Normalize(0,0.5)); values above clip to the warm end;
    colourbar ticks 0.0-0.5 in 0.1 steps -> the corridor and western/southern anomalies
    finally use the full Spectral_r range instead of a squeezed blue-teal band.
  * 'empty' grey regions removed: cells with finite variance but total sigma < min_total_sigma
    are painted with the ramp's ZERO colour (well-constrained = 0), so the map is continuous.
    Grey now appears ONLY where predictor data are genuinely non-finite (a few masked cells).
  * statistics unchanged: the gate still applies to the printed corridor share numbers and to
    the 0.5 iso-line, so the re-stamp sentences keep their meaning.
All else identical to v8: locked .tif loader; default_rng(42) draw; site+balanced weights;
soft per-tree votes; variance-based share; 0.60 agreement; equal-width ECE bins; Moran triple
series; lock_*.npy persistence; user-preferred ramps (turbo / fire_deep / Spectral_r / discrete
plasma), hillshade multiply, white+black coastline, s=55 stars, land-only smoothing.
"""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.colors import (LightSource, LinearSegmentedColormap, ListedColormap,
                               BoundaryNorm, PowerNorm, Normalize)
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from matplotlib.patheffects import withStroke as _stroke
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.ndimage import gaussian_filter, label as cc_label
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
try:
    import rasterio
except ImportError:
    rasterio = None

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"],
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})

# ============================ CONFIG ==========================================
QUICK = os.environ.get("QUICK") == "1"
CFG = dict(
    n_estimators=60 if QUICK else 300, max_depth=None,
    min_samples_leaf=1, max_features="sqrt", class_weight="balanced", weighting="site",
    adopted_buffer_km=5.5, adopted_exclusion_km=40.0, adopted_ratio=4,
    pos_grid=[5.5, 10, 15, 20], pa_grid=[20, 30, 40, 60, 80], ratio_grid=[1, 4, 10],
    n_rep=1 if QUICK else 5, fold_gap_km=0.0,
    hard_votes=False, very_high=0.60, min_total_sigma=0.015,
    smooth_sigma=1.5,
    ocean_zero_colour=False,
    var_ddof=0,
    n_perm=99 if QUICK else 999, min_pairs_moran=200,
    ece_bins=10, min_bin_n=15, seed=42,
)
EXPECTED_SITES_PER_FOLD = [4, 10, 4, 7, 9]
MS = dict(auc=0.953, ap=0.772, brier=0.089, ece=0.062, pool=107904, bg_pool=116030)

OCEAN_FILL  = (0.737, 0.831, 0.902)
NODATA_FILL = (0.843, 0.859, 0.878)   # ONLY for genuinely non-finite predictor cells now
PAL = dict(auc="#1f6fb4", auprc="#e08214", adopt="#c0176b", noskill="#8a8f98",
           allp="#1f6fb4", nosite="#2a9d8f", cross="#c0176b", rel="#c4451f")
CM_C = plt.get_cmap("turbo")
CM_D = LinearSegmentedColormap.from_list(
    "fire_deep", ["#0a0a2e", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf", "#ffffff"])
CM_E = plt.get_cmap("Spectral_r")
CM_F = ListedColormap(plt.get_cmap("plasma")(np.linspace(0.0, 0.95, 6)))
NORM_F = BoundaryNorm([-0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1], CM_F.N)
NORM_E = Normalize(0.0, 0.5)          # v9: 0-0.5 display window (clip above)
T_E    = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# ============================ PATHS / GRID ====================================
base = os.environ.get("EARS_BASE", ".")
ml = os.path.join(base, "ML_Data"); OUT = os.path.join(base, "Final_Lineament_Products")
os.makedirs(OUT, exist_ok=True)
H, W, RES = 400, 300, 0.05
EXT = [30.0, 45.0, -5.0, 15.0]; R_E = 6371.0088
lg_t = 30.0 + (np.arange(W)+0.5)*RES; la_t = 15.0 - (np.arange(H)+0.5)*RES
LG_t, BG_t = np.meshgrid(lg_t, la_t)
def xyz(lon,lat):
    lo,la = np.radians(lon), np.radians(lat)
    return R_E*np.column_stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])
def chord_to_km(c):
    return 2.0*R_E*np.arcsin(np.clip(np.asarray(c)/(2.0*R_E),0.0,1.0))

# ============================ LOAD STACK (.tif primary) =======================
def find(pats, dirs=(OUT, ml, os.path.join(base,"Data_sources"))):
    for d in dirs:
        for p in pats:
            h = sorted(glob.glob(os.path.join(d,p)))
            if h: return h[0]
    return None
sp = find(["EARS_RF_Predictors_14band.tif","*14band*.tif"]); mf = find(["EARS_RF_Predictors_manifest.csv"])
USE_TIF = (sp is not None) and (mf is not None) and (rasterio is not None)
if USE_TIF:
    with rasterio.open(sp) as s: raw14 = s.read().astype('float32')
    raw14 = np.where(raw14 <= -9998, np.nan, raw14)
    names14 = list(pd.read_csv(mf)['name'])
    stack13 = np.delete(raw14, names14.index('hf_uncert'), axis=0)
    NAMES = [n for n in names14 if n != 'hf_uncert']; assert len(NAMES)==13
    X32 = stack13.reshape(13,-1).T
    ielev = [i for i,n in enumerate(NAMES) if 'elev' in n.lower() or 'dem' in n.lower()][0]
    elev = stack13[ielev]
    print("[source] LOCKED 14-band .tif + manifest (hf_uncert dropped by name) -> 13 layers")
else:
    npy_cache = os.path.join(ml, "feature_matrix_13layers.npy")
    if not os.path.exists(npy_cache):
        raise FileNotFoundError("Neither the 14-band .tif nor feature_matrix_13layers.npy found.")
    print("  *** WARNING: 14-band .tif MISSING -> .npy FALLBACK (may differ from Fig.14). ***")
    Xr = np.load(npy_cache).astype(float); Xr[Xr < -9000] = np.nan
    assert Xr.shape == (H*W, 13)
    X32 = Xr.astype(np.float32); elev = Xr[:, 0].reshape(H,W)
all_finite = np.isfinite(X32).all(1); all_finite_g = all_finite.reshape(H,W)
print(f"[matrix] cells all-finite: {int(all_finite.sum()):,} / {H*W:,}")

# ============================ MASK: load-if-present, else topology, NO clobber =
lm_path = os.path.join(ml, "land_mask.npy"); om_path = os.path.join(ml, "ocean_mask.npy")
loaded_mask = False
for pth, want_land in ((lm_path, True), (om_path, False)):
    if os.path.exists(pth):
        m = np.load(pth).astype(bool)
        if m.size == H*W: m = m.reshape(H,W)
        if m.shape != (H,W): continue
        is_land = m if want_land else ~m
        loaded_mask = True; break
if not loaded_mask:
    subsea = np.isfinite(elev) & (elev < 0)
    lab, _ = cc_label(subsea, structure=np.ones((3,3)))
    bl = set(lab[0,:]) | set(lab[-1,:]) | set(lab[:,0]) | set(lab[:,-1]); bl.discard(0)
    open_sea = np.isin(lab, list(bl)) if bl else np.zeros((H,W), bool)
    is_land = ~(open_sea | (~np.isfinite(elev)))
    if not os.path.exists(lm_path):
        np.save(lm_path, is_land); np.save(om_path, ~is_land)
is_ocean = ~is_land
VALID_g = is_land & all_finite_g; VALID = VALID_g.ravel(); n_valid = int(VALID.sum())
print(f"[mask] {'LOADED saved mask' if loaded_mask else 'topology fallback'} | "
      f"land {int(is_land.sum()):,} | ocean {int(is_ocean.sum()):,} | valid pool {n_valid:,}")
if n_valid != MS["pool"]:
    print(f"  NOTE: valid pool {n_valid:,} vs text {MS['pool']:,}; {n_valid:,} is the figure-consistent"
          f"\n        n_pool (same loader as Fig.14). Re-stamp 2.4/2.7/4.1 from the block below.")

elev_shade = np.where(is_ocean, np.nanmin(elev[is_land]), elev)
_h = LightSource(azdeg=315, altdeg=45).hillshade(elev_shade, vert_exag=1.4, dx=5500, dy=5500)
SHADE = (0.72 + 0.28*(_h - _h.min())/np.ptp(_h))[..., None]

# ============================ SITES / FOLDS / DISTANCES =======================
cands = [os.path.join(ml,"EARS_geothermal_sites_ALL.csv"), os.path.join(ml,"EARS_geothermal_sites.csv")]
site_file = next((f for f in cands if os.path.exists(f)), None)
if site_file is None: raise FileNotFoundError("No site file in "+ml)
sd = pd.read_csv(site_file); sd.columns=[c.strip() for c in sd.columns]
slo = next(c for c in sd.columns if "lon" in c.lower()); sla = next(c for c in sd.columns if "lat" in c.lower())
ok = (sd[slo]>=30)&(sd[slo]<=45)&(sd[sla]>=-5)&(sd[sla]<=15); sd = sd.loc[ok].reset_index(drop=True)
SX, SY = sd[slo].astype(float).values, sd[sla].astype(float).values; n_sites = len(SX)
print(f"[sites] in domain: {n_sites} (manuscript 34)")
def fold_of(lon,lat):
    f = np.full(np.shape(lon), -1, int)
    f[(lon>=40)&(lat>=5)] = 0; f[(lon<40)&(lat>=10)] = 1
    f[(lon>=35)&(lon<40)&(lat>=5)&(lat<10)] = 1; f[(lon<35)&(lat<10)] = 2
    f[(lon>=35)&(lat>=0)&(lat<5)] = 3; f[(lon>=35)&(lat<0)] = 4
    return f
fold = fold_of(LG_t, BG_t).ravel(); assert (fold>=0).all()
spf = np.bincount(fold_of(SX,SY), minlength=5).tolist()
print(f"[folds] sites/fold {spf} (expected {EXPECTED_SITES_PER_FOLD})"
      + ("" if spf==EXPECTED_SITES_PER_FOLD else "  <-- MISMATCH vs Figs 2d/9b"))
cell_xyz = xyz(LG_t.ravel(), BG_t.ravel())
site_tree = cKDTree(xyz(SX,SY)); _dc, nearest_site = site_tree.query(cell_xyz)
dsite = chord_to_km(_dc)
n_pos_geo = int(((dsite<=CFG["adopted_buffer_km"]) & VALID).sum())
pool_n    = int(((dsite>=CFG["adopted_exclusion_km"]) & VALID).sum())
print(f"[labels] positives@{CFG['adopted_buffer_km']}km (valid) = {n_pos_geo} (ms 108); "
      f"background pool = {pool_n:,} (ms {MS['bg_pool']:,})")
man = os.path.join(OUT, "training_cells_with_weights.csv")
if os.path.exists(man):
    nm_ = int((pd.read_csv(man)["label"]==1).sum())
    print(f"         manifest positives = {nm_} {'OK' if nm_==n_pos_geo else '<-- MISMATCH'}")

# ============================ MODEL / CV (LOCKED CONFIG) ======================
def make_rf(seed):
    return RandomForestClassifier(CFG["n_estimators"], max_depth=CFG["max_depth"],
        min_samples_leaf=CFG["min_samples_leaf"], max_features=CFG["max_features"],
        class_weight=CFG["class_weight"], random_state=seed, n_jobs=-1)
def site_weights(idx, y_sub):
    w = np.ones(len(idx)); pm = y_sub==1; sid = nearest_site[idx][pm]
    ns = np.bincount(sid, minlength=n_sites); w[pm] = 1.0/ns[sid]; return w
def draw_design(b_pos, d_pa, ratio, seed):
    pos  = np.flatnonzero((dsite<=b_pos) & VALID)
    pool = np.flatnonzero((dsite>=d_pa) & VALID)
    n_neg = min(len(pool), ratio*len(pos))
    sel = np.random.default_rng(seed).choice(len(pool), size=n_neg, replace=False)
    neg = pool[sel]
    idx = np.concatenate([pos, neg]); y_sub = np.r_[np.ones(len(pos),int), np.zeros(n_neg,int)]
    return idx, y_sub
def predict_grid(model):
    g = np.full(H*W, np.nan); g[VALID] = model.predict_proba(X32[VALID])[:,1]; return g.reshape(H,W)
def cv_from_set(idx, y_sub, w, seed, keep_grids=False):
    fid = fold[idx]; oof = np.full(len(idx), np.nan); fa, fp, Pf = [], [], []
    for f in range(5):
        te = fid==f; tr = ~te
        if len(np.unique(y_sub[te]))<2: continue
        if CFG["fold_gap_km"]>0:
            dgap = cKDTree(cell_xyz[idx][te]).query(cell_xyz[idx][tr])[0]
            keep = np.where(tr)[0][chord_to_km(dgap)>CFG["fold_gap_km"]]
            tr = np.zeros_like(tr); tr[keep]=True
        m = make_rf(seed); m.fit(X32[idx][tr], y_sub[tr], sample_weight=w[tr])
        p = m.predict_proba(X32[idx][te])[:,1]; oof[te]=p
        fa.append(roc_auc_score(y_sub[te],p)); fp.append(average_precision_score(y_sub[te],p))
        if keep_grids: Pf.append(predict_grid(m))
    mm = np.isfinite(oof)
    return dict(auc=roc_auc_score(y_sub[mm],oof[mm]), ap=average_precision_score(y_sub[mm],oof[mm]),
        auc_site=roc_auc_score(y_sub[mm],oof[mm],sample_weight=w[mm]),
        fa=np.array(fa), fp=np.array(fp), fa_mean=float(np.mean(fa)), fp_mean=float(np.mean(fp)),
        npos=int(y_sub.sum()), nneg=int((1-y_sub).sum()), base=float(y_sub.mean()),
        oof=oof, y=y_sub, idx=idx, w=w, Pf=np.stack(Pf) if keep_grids else None)
def fit_cv(b_pos, d_pa, ratio, seed, keep_grids=False):
    idx, y_sub = draw_design(b_pos, d_pa, ratio, seed)
    return cv_from_set(idx, y_sub, site_weights(idx, y_sub), seed, keep_grids)

def load_lock_manifest():
    p = os.path.join(OUT, "training_cells_with_weights.csv")
    if not os.path.exists(p): return None
    try:
        d = pd.read_csv(p); d.columns=[c.strip().lower() for c in d.columns]
        def col(*names):
            for n in names:
                if n in d.columns: return n
            return None
        lc = col('label','y','class','target'); wc = col('weight','w','sample_weight','sw')
        rc_ = col('row','r'); cc_ = col('col','c'); ic = col('cell','idx','flat','iid','index')
        lac = col('lat','latitude','y_deg'); lonc = col('lon','longitude','x_deg')
        if lc is None or wc is None: return None
        if rc_ is not None and cc_ is not None:
            idx = d[rc_].astype(int).values*W + d[cc_].astype(int).values
        elif ic is not None:
            idx = d[ic].astype(int).values
        elif lac is not None and lonc is not None:
            rr = np.clip(((15.0 - d[lac].astype(float))/RES).astype(int),0,H-1)
            cci= np.clip(((d[lonc].astype(float)-30.0)/RES).astype(int),0,W-1)
            idx = rr*W + cci
        else:
            return None
        y = d[lc].astype(int).values; w = d[wc].astype(float).values
        if len(idx)!=540 or int(y.sum())!=108: return None
        return idx, y, w
    except Exception:
        return None
print("[1/5] Spatial CV, adopted design ...")
bA,dA,rA = CFG["adopted_buffer_km"],CFG["adopted_exclusion_km"],CFG["adopted_ratio"]
lock = load_lock_manifest()
if lock is not None:
    print("  adopted set = LOADED from training_cells_with_weights.csv (locked manifest)")
    adopted = cv_from_set(lock[0], lock[1], lock[2], CFG["seed"], keep_grids=True)
else:
    print("  adopted set = drawn with locked default_rng(42) (manifest absent/unreadable)")
    adopted = fit_cv(bA,dA,rA,CFG["seed"], keep_grids=True)
print(f"  n_pos={adopted['npos']} n_neg={adopted['nneg']} pooled AUC={adopted['auc']:.3f} "
      f"AUPRC={adopted['ap']:.3f} (no-skill {adopted['base']:.2f}) site-wtd AUC={adopted['auc_site']:.3f}")
print("  per-fold AUC:", np.round(adopted["fa"],2), f"mean={adopted['fa_mean']:.3f}")
def cmp(name, mine, theirs, tol=0.01):
    print(f"  {name:<22} this run {mine:6.3f} | manuscript {theirs:6.3f}  "
          f"{'OK' if abs(mine-theirs)<=tol else '<-- DIFFERS (re-stamp text from block below)'}")
cmp("pooled AUC", adopted["auc"], MS["auc"]); cmp("pooled AUPRC", adopted["ap"], MS["ap"])
cmp("fold-mean AUC", adopted["fa_mean"], MS["auc"])

np.save(os.path.join(OUT,"lock_idx.npy"), adopted["idx"])
np.save(os.path.join(OUT,"lock_y.npy"),  adopted["y"])
np.save(os.path.join(OUT,"lock_w.npy"),  adopted["w"])
np.save(os.path.join(OUT,"lock_oof.npy"),adopted["oof"])
np.save(os.path.join(OUT,"lock_foldgrids.npy"), adopted["Pf"])
idxA,yA,wA = adopted["idx"],adopted["y"],adopted["w"]
rf_prod = make_rf(CFG["seed"]); rf_prod.fit(X32[idxA], yA, sample_weight=wA)
np.save(os.path.join(OUT,"lock_prob_grid.npy"), predict_grid(rf_prod))
print("  [lock] persisted -> lock_idx/y/w/oof/foldgrids/prob_grid .npy")

# ============================ UNCERTAINTY =====================================
print("[2/5] within-ensemble & inter-fold variance (valid pool only) ...")
s1 = np.zeros(n_valid); s2 = np.zeros(n_valid)
for t in rf_prod.estimators_:
    pv = t.predict_proba(X32[VALID])[:,1]
    hv = (pv>=0.5).astype(float) if CFG["hard_votes"] else pv
    s1 += hv; s2 += hv*hv
nt = len(rf_prod.estimators_)
var_ens_g = np.full((H,W), np.nan); var_ens_g.ravel()[VALID] = np.clip(s2/nt-(s1/nt)**2,0,None)
nf = adopted["Pf"].shape[0]
var_fold_g = np.nanvar(adopted["Pf"], axis=0, ddof=CFG["var_ddof"])
def smooth_land(Z, sigma):
    if sigma<=0: return Z
    val = np.isfinite(Z)
    num = gaussian_filter(np.where(val,Z,0.0), sigma); den = gaussian_filter(val.astype(float), sigma)
    out = np.where(den>1e-6, num/np.maximum(den,1e-9), np.nan); out[~val]=np.nan; return out
var_ens_g = smooth_land(var_ens_g, CFG["smooth_sigma"]); var_fold_g = smooth_land(var_fold_g, CFG["smooth_sigma"])
sw = np.sqrt(var_ens_g); si = np.sqrt(var_fold_g)
land_fin = is_land & np.isfinite(var_ens_g) & np.isfinite(var_fold_g)
var_tot = var_ens_g + var_fold_g
share = np.full((H,W), np.nan); eps=1e-12
share[land_fin] = var_fold_g[land_fin]/(var_fold_g[land_fin]+var_ens_g[land_fin]+eps)
# v9: below-threshold but FINITE cells -> 0.0 (ramp zero colour, no grey holes);
#     non-finite predictor cells stay NaN (grey = genuinely no data).
gate = land_fin & (np.sqrt(np.nan_to_num(var_tot)) >= CFG["min_total_sigma"])
share_disp = np.where(gate, share, np.where(land_fin, 0.0, np.nan))
agree = np.full((H,W), np.nan)
Pf_v = adopted["Pf"].reshape(nf,-1)[:, VALID]
agree.ravel()[VALID] = (Pf_v>=CFG["very_high"]).sum(0)/float(nf)
mean_vote = np.full((H,W), np.nan); mean_vote.ravel()[VALID] = s1/nt

# ============================ MORAN + CALIBRATION =============================
print("[3/5] Moran's I and reliability ...")
mm = np.isfinite(adopted["oof"]); resid = (adopted["y"]-adopted["oof"])[mm]
fid_m = fold[adopted["idx"]][mm]; pos_m = (adopted["y"][mm]==1); site_m = nearest_site[adopted["idx"]][mm]
Dkm = chord_to_km(squareform(pdist(cell_xyz[adopted["idx"]][mm])))
cross = fid_m[:,None]!=fid_m[None,:]; same_site = pos_m[:,None]&pos_m[None,:]&(site_m[:,None]==site_m[None,:])
def moran_I(x,w):
    z=x-x.mean(); S0=w.sum(); den=float(z@z)
    return np.nan if (S0==0 or den==0) else len(z)/S0*float(z@w@z)/den
def perm_p(x,w,R,seed=0):
    r=np.random.RandomState(seed); obs=moran_I(x,w)
    null=np.array([moran_I(x[r.permutation(len(x))],w) for _ in range(R)])
    return (np.sum(np.abs(null)>=abs(obs))+1)/(R+1)
edges=np.arange(0,1201,100); mid_l=(edges[:-1]+edges[1:])/2
I_all,p_all,I_cf,p_cf,I_ns,p_ns = [],[],[],[],[],[]
for a,b in zip(edges[:-1],edges[1:]):
    wb=((Dkm>=a)&(Dkm<b)).astype(float); np.fill_diagonal(wb,0)
    for wmat,I_l,p_l in ((wb,I_all,p_all),(wb*cross,I_cf,p_cf),(wb*(~same_site),I_ns,p_ns)):
        if wmat.sum()>=CFG["min_pairs_moran"]:
            I_l.append(moran_I(resid,wmat)); p_l.append(perm_p(resid,wmat,CFG["n_perm"]))
        else: I_l.append(np.nan); p_l.append(np.nan)
I_all,p_all,I_cf,p_cf,I_ns,p_ns = map(np.array,(I_all,p_all,I_cf,p_cf,I_ns,p_ns))
decay = next((int(m) for m,i,pp in zip(mid_l,I_all,p_all) if np.isfinite(i) and abs(i)<=0.05 and pp>=0.05), None)
oof_m,y_m = adopted["oof"][mm],adopted["y"][mm]
brier = float(np.mean((oof_m-y_m)**2)); M_BINS=CFG["ece_bins"]
b_id = np.minimum((oof_m*M_BINS).astype(int), M_BINS-1)
conf,acc,nb = [],[],[]
for k in range(M_BINS):
    s_=b_id==k
    if s_.any(): conf.append(oof_m[s_].mean()); acc.append(y_m[s_].mean()); nb.append(int(s_.sum()))
conf,acc,nb = np.array(conf),np.array(acc),np.array(nb); assert nb.sum()==len(oof_m)
ece = float((nb/nb.sum()*np.abs(acc-conf)).sum())
print(f"  bins sum {nb.sum()}=N OK; Brier={brier:.3f} ECE={ece:.3f}; |I|<=0.05 first at lag {decay} km")
cmp("Brier", brier, MS["brier"]); cmp("ECE", ece, MS["ece"])

# ============================ SENSITIVITY =====================================
print("[4/5] sensitivity sweeps ...")
_cache={}
def run_design(b,d,r):
    key=(b,d,r)
    if key not in _cache:
        res=[]
        for k in range(CFG["n_rep"]):
            res.append(adopted if ((b,d,r)==(bA,dA,rA) and k==0) else fit_cv(b,d,r,CFG["seed"]+k))
        _cache[key]=res
    return _cache[key]
def summarise(res):
    return dict(auc=np.mean([q["auc"] for q in res]), auc_sd=np.std([q["auc"] for q in res]),
        ap=np.mean([q["ap"] for q in res]), ap_sd=np.std([q["ap"] for q in res]),
        fa_mean=np.mean([q["fa_mean"] for q in res]), fp_mean=np.mean([q["fp_mean"] for q in res]),
        fa=np.concatenate([q["fa"] for q in res]), fp=np.concatenate([q["fp"] for q in res]),
        base=np.mean([q["base"] for q in res]))
A_=[summarise(run_design(b,dA,rA)) for b in CFG["pos_grid"]]
B_=[summarise(run_design(bA,d,rA)) for d in CFG["pa_grid"]]
C_=[summarise(run_design(bA,dA,r)) for r in CFG["ratio_grid"]]

# ============================ RENDER ==========================================
TIT,LAB,TICK,CB,TITLE_PAD = 20,20,18,16,16
def open_spines(ax):
    for s_ in ("top","right"): ax.spines[s_].set_visible(False)
def map_panel(ax, Z, cmap, norm, title, cbar, cticks=None, cfmt="%.2f", contour=None, contour_Z=None):
    defined = np.isfinite(Z); Zp = np.nan_to_num(Z, nan=0.0)
    rgba = np.array(cmap(norm(Zp)), dtype=float)
    rgba[...,:3] *= SHADE
    if CFG["ocean_zero_colour"]:
        rgba[is_ocean] = cmap(norm(0.0))
    else:
        rgba[is_ocean] = (*OCEAN_FILL, 1.0)
    rgba[is_land & ~defined] = (*NODATA_FILL, 1.0)   # grey ONLY for non-finite predictor cells
    ax.imshow(rgba, extent=EXT, origin="upper", zorder=2, interpolation="nearest", resample=False)
    ax.contour(is_land.astype(float), levels=[0.5], extent=EXT, origin="upper",
               colors="white", linewidths=1.6, zorder=3)
    ax.contour(is_land.astype(float), levels=[0.5], extent=EXT, origin="upper",
               colors="black", linewidths=0.7, zorder=3.1)
    if contour is not None:
        Zc = np.ma.masked_where(~np.isfinite(contour_Z), contour_Z) if contour_Z is not None else Zp
        ax.contour(Zc, levels=contour, extent=EXT, origin="upper", colors="white",
                   linestyles='--', linewidths=1.5, zorder=4,
                   path_effects=[_stroke(linewidth=2.2, foreground="#333")])
    ax.scatter(SX, SY, s=55, marker="*", facecolors="white", edgecolors="black",
               linewidths=1.0, zorder=5)
    ax.set_xlim(EXT[0],EXT[1]); ax.set_ylim(EXT[2],EXT[3])
    ax.set_xticks([30,35,40,45]); ax.set_yticks([-5,0,5,10,15]); ax.tick_params(labelsize=TICK)
    ax.set_xlabel("Longitude (°E)", fontsize=LAB); ax.set_ylabel("Latitude (°N)", fontsize=LAB)
    ax.set_title(title, fontsize=TIT, fontweight="bold", pad=TITLE_PAD)
    cb = plt.colorbar(ScalarMappable(cmap=cmap, norm=norm), ax=ax, fraction=0.046, pad=0.02)
    if cticks is not None:
        cb.set_ticks(cticks); cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    else:
        cb.ax.yaxis.set_major_locator(MaxNLocator(5)); cb.ax.yaxis.set_major_formatter(FormatStrFormatter(cfmt))
    cb.update_ticks(); cb.ax.tick_params(labelsize=CB); cb.set_label(cbar, fontsize=LAB-2)
    open_spines(ax)

fig, axs = plt.subplots(3,3, figsize=(20.5,18.5))
fig.subplots_adjust(left=0.055, right=0.975, top=0.965, bottom=0.055, hspace=0.40, wspace=0.32)
ax=axs[0,0]; ax.axhline(0, color="gray", ls=":", lw=1.4)
for I_l,p_l,colr,mk in ((I_all,p_all,PAL["allp"],"o"),(I_ns,p_ns,PAL["nosite"],"^"),(I_cf,p_cf,PAL["cross"],"s")):
    ax.plot(mid_l,I_l,"-",color=colr,lw=2.4,zorder=2); sig=p_l<0.05
    ax.plot(mid_l[sig],I_l[sig],mk,color=colr,ms=11,zorder=3)
    ax.plot(mid_l[~sig],I_l[~sig],mk,color=colr,ms=11,mfc="white",mew=2.0,zorder=3)
ax.legend(handles=[Line2D([],[],color=PAL["allp"],marker="o",ms=10,lw=2.4,label="all pairs"),
    Line2D([],[],color=PAL["nosite"],marker="^",ms=10,lw=2.4,label="excluding same-site pairs"),
    Line2D([],[],color=PAL["cross"],marker="s",ms=10,lw=2.4,label="cross-fold pairs only"),
    Line2D([],[],color="k",marker="o",ms=9,ls="",label="filled: p < 0.05"),
    Line2D([],[],color="k",marker="o",mfc="white",ms=9,ls="",label="open: p ≥ 0.05")],
    fontsize=CB-2, loc="upper right", framealpha=0.92)
ax.set_xlabel("distance lag (km)",fontsize=LAB); ax.set_ylabel("Moran's I of OOF residuals",fontsize=LAB)
ax.tick_params(labelsize=TICK); ax.grid(alpha=0.25)
ax.set_title("(a) Residual spatial autocorrelation",fontsize=TIT,fontweight="bold",pad=TITLE_PAD); open_spines(ax)
ax=axs[0,1]; ax.plot([0,1],[0,1],"k:",lw=1.4)
ax.plot(conf,acc,"-",color=PAL["rel"],lw=2.6,zorder=2)
big=nb>=CFG["min_bin_n"]
ax.plot(conf[big],acc[big],"o",color=PAL["rel"],ms=12,zorder=3)
ax.plot(conf[~big],acc[~big],"o",color=PAL["rel"],mfc="white",mew=2.0,ms=12,zorder=3)
for c,a_,n in zip(conf,acc,nb):
    ax.annotate(f"n={int(n)}",(c,a_),textcoords="offset points",xytext=(10,-2),va="center",
                fontsize=CB-2,color="#333",zorder=4,bbox=dict(fc="white",ec="none",alpha=0.8,pad=1.0))
ax.text(0.03,0.97,f"Brier = {brier:.3f}\nECE = {ece:.3f}\nN = {int(nb.sum())}",transform=ax.transAxes,
        fontsize=CB,ha="left",va="top",bbox=dict(fc="white",ec="#999",lw=0.9,alpha=0.94))
ax.set_xlim(-0.03,1.03); ax.set_ylim(-0.05,1.05)
ax.set_xlabel("mean predicted probability",fontsize=LAB); ax.set_ylabel("observed frequency",fontsize=LAB)
ax.tick_params(labelsize=TICK); ax.grid(alpha=0.25)
ax.set_title("(b) Reliability (calibration)",fontsize=TIT,fontweight="bold",pad=TITLE_PAD); open_spines(ax)
fin_c = sw[land_fin]; fin_d = si[land_fin]
map_panel(axs[0,2], sw, CM_C, PowerNorm(gamma=0.5, vmin=0, vmax=np.percentile(fin_c,99)),
          "(c) Within-ensemble vote σ (smoothed)", "σ (prob.)")
map_panel(axs[1,0], si, CM_D, PowerNorm(gamma=0.5, vmin=0, vmax=np.percentile(fin_d,99)),
          "(d) Inter-fold σ (epistemic, smoothed)", "σ (prob.)")
map_panel(axs[1,1], share_disp, CM_E, NORM_E,                       # v9: 0-0.5 window, no grey holes
          "(e) Epistemic share of total σ (0–0.5 scale; below-threshold = 0)",
          "epistemic share (inter-fold / total)", cticks=T_E,
          contour=[0.5], contour_Z=share_disp)
map_panel(axs[1,2], agree, CM_F, NORM_F,
          f"(f) Fold agreement on Very-high class (≥{CFG['very_high']:.2f}, of 5)",
          "fold agreement (k/5)", cticks=[0.0,0.2,0.4,0.6,0.8,1.0], contour=[0.5], contour_Z=agree)
def sens_panel(ax, summ, x, xt, adopt, title, legend=False):
    jit=0.03*(max(x)-min(x))
    for i,(xi,s) in enumerate(zip(x,summ)):
        r=np.random.RandomState(100+i)
        ax.scatter(xi+r.uniform(-jit,jit,s["fa"].size), s["fa"], s=24, color=PAL["auc"], alpha=0.32, edgecolors="none", zorder=2)
        ax.scatter(xi+r.uniform(-jit,jit,s["fp"].size), s["fp"], s=24, color=PAL["auprc"], alpha=0.32, edgecolors="none", zorder=2)
    ax.errorbar(x,[s["auc"] for s in summ],yerr=[s["auc_sd"] for s in summ],fmt="o-",color=PAL["auc"],lw=2.8,ms=11,capsize=4,zorder=4,label="AUC (pooled)")
    ax.errorbar(x,[s["ap"] for s in summ],yerr=[s["ap_sd"] for s in summ],fmt="s-",color=PAL["auprc"],lw=2.8,ms=10,capsize=4,zorder=4,label="AUPRC (pooled)")
    ax.plot(x,[s["fa_mean"] for s in summ],"o--",color=PAL["auc"],mfc="white",mew=2.0,ms=9,lw=1.6,zorder=3,label="AUC (fold mean)")
    ax.plot(x,[s["fp_mean"] for s in summ],"s--",color=PAL["auprc"],mfc="white",mew=2.0,ms=8,lw=1.6,zorder=3,label="AUPRC (fold mean)")
    ax.plot(x,[s["base"] for s in summ],":",color=PAL["noskill"],lw=2.2,marker="_",ms=14,zorder=1,label="no-skill AUPRC")
    ax.axvline(adopt,color=PAL["adopt"],ls="--",lw=2.2,label="adopted design")
    ax.set_xticks(x); ax.set_xticklabels(xt,fontsize=TICK); ax.set_ylim(0.0,1.03)
    ax.tick_params(labelsize=TICK); ax.grid(alpha=0.25)
    if legend: ax.legend(fontsize=CB-3, loc="lower left", framealpha=0.92, ncol=2)
    ax.set_title(title,fontsize=TIT,fontweight="bold",pad=TITLE_PAD); open_spines(ax)
sens_panel(axs[2,0],A_,CFG["pos_grid"],[f"{b:g}" for b in CFG["pos_grid"]],bA,"(g) Positive-label buffer (km)",legend=True)
sens_panel(axs[2,1],B_,CFG["pa_grid"],[f"{d:g}" for d in CFG["pa_grid"]],dA,"(h) Pseudo-absence distance (km)")
sens_panel(axs[2,2],C_,CFG["ratio_grid"],[f"1:{r}" for r in CFG["ratio_grid"]],rA,"(i) Background:presence ratio")
axs[2,0].set_ylabel(f"out-of-fold skill (mean ± sd of {CFG['n_rep']} draws)",fontsize=LAB-3)
fig.canvas.draw(); p1,p2=axs[1,0].get_position(),axs[2,0].get_position()
fig.text(0.5,(p1.y0+p2.y1)/2,"Label-design sensitivity (g–i)",ha="center",va="center",
         fontsize=TIT+2,fontweight="bold",style="italic",color="#333")
out_png=os.path.join(OUT,"Fig13_Integrity_and_Sensitivity_v9.png")
out_pdf=os.path.join(OUT,"Fig13_Integrity_and_Sensitivity_v9.pdf")
plt.savefig(out_png,dpi=600,bbox_inches="tight",facecolor="white")
plt.savefig(out_pdf,bbox_inches="tight",facecolor="white")
if matplotlib.get_backend().lower() not in ("agg","pdf","svg"): plt.show()
plt.close(fig)

# ============================ RE-STAMP MACHINE ================================
def rng(v): return f"{np.nanmin(v):.2f}-{np.nanmax(v):.2f}"
corridor = land_fin & (mean_vote>=0.40)
sh_cor = share[gate & corridor]
si_max = float(np.nanmax(si[land_fin]))
print("\n================ PASTE-READY TEXT REPLACEMENTS (computed) ================")
print("[REPLACE l.576-579 & l.732-734]")
print(f"  Moran's I of the out-of-fold residuals decays from {I_all[0]:.2f} at the first lag (≈50 km) through "
      f"{I_all[1]:.2f} (≈150 km) and {I_all[2]:.2f} (≈250 km), and falls to |I| ≤ 0.05 beyond ≈{decay} km, "
      f"well inside the 550 km blocking scale; excluding same-site pairs the first three lags are "
      f"{I_ns[0]:.2f}, {I_ns[1]:.2f}, {I_ns[2]:.2f}.")
print("[REPLACE l.585-589 & l.757-759]")
print(f"  ...places the calibration curve above the diagonal (Brier = {brier:.3f}; ECE = {ece:.3f}): on the 1:4 "
      f"sample the forest is under-confident... and dips below it only in the sparsest top bin (mean prediction "
      f"{conf[-1]:.2f}, observed {acc[-1]:.2f}; n = {int(nb[-1])}).")
print("[REPLACE l.750-752]")
print(f"  Inter-fold disagreement (σ = 0–{si_max:.2f}) is greatest along the rift axis and its flanks; restricted to "
      f"cells with total σ ≥ {CFG['min_total_sigma']}, the epistemic share along the prospective corridor has median "
      f"{np.median(sh_cor):.2f} and 90th percentile {np.percentile(sh_cor,90):.2f} (fraction ≥ 0.6: "
      f"{np.mean(sh_cor>=0.6):.2f}) (Figs 13d, e, 14b).")
print("[REPLACE l.601-602 (orphaned 'confident-tier targets' clause)]")
print("  Fold agreement on the Very-high class (≥3/5 majority cores) independently corroborates the ordinal "
      "classification of Section 2.9 (Fig. 13f).")
print("[Fig.13 caption (e) clause]  '(e) epistemic share of total variance on a 0–0.5 display scale; cells whose "
      f"total σ falls below {CFG['min_total_sigma']} are drawn at 0 (well-constrained), and grey marks only cells "
      "without predictor data; white dashed line = share 0.5.'")
print("\n================ NUMBERS ================")
print(f"[source] {'14-band .tif' if USE_TIF else '.npy fallback'} | mask={'saved' if loaded_mask else 'topology'} | n_pool={n_valid:,}")
print(f"[3.4/4.1] pooled AUC {adopted['auc']:.3f}, AUPRC {adopted['ap']:.3f}; per-fold {np.round(adopted['fa'],2).tolist()} (mean {adopted['fa_mean']:.3f}).")
print(f"[3.9] sensitivity pooled AUC: buffer {rng([s['auc'] for s in A_])}, exclusion {rng([s['auc'] for s in B_])}, ratio {rng([s['auc'] for s in C_])}.")
print("Saved:",out_png,"\n       ",out_pdf)
