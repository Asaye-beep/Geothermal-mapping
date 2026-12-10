"""
Fig12_SHAP_Synergy_LOCKED_v5.py  --  v4 science + palette, PLUS reviewer A1/B13 closure.
A1 (cell-count reconciliation):
  * prints a full ledger: 120,000 full grid -> land mask -> onshore >40 km (the '116,030')
    -> 13-band finite modelling pool -> eligible-in-pool -> 108 pos / 432 bg -> synergy sum.
  * diagnoses the old '107,904' (14-band-finite pool) and instructs which single number to use.
  * ASSERTS sum(synergy n) == modelling pool (the four classes partition the pool, not the raw grid).
B13 (interaction uncertainty + reproducible 'density>0'):
  * gaussian_filter(..., truncate=4.0) made explicit -> support = 4*sigma ~= 120 km for sigma=30 km.
  * 1-degree block bootstrap (B=500) 95% CI on the observed-minus-additive interaction contrast.
Everything else identical to v4: locked RF/SHAP on the legacy .tif column (siblings untouched),
corrected area-normalised seismicity for display/classes, shared linear 0-SEIS_VMAX window (=Fig.7c),
warm-gold (a,d), cream diagonal '1', simplified colourbar labels, pool synergy (c), JSON + re-stamps.
"""
import os, glob, warnings, json
import numpy as np, pandas as pd, rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import cKDTree
from scipy import ndimage as _nd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
import shap
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS']='ignore'
plt.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'ps.fonttype':42,
                     'figure.facecolor':'white','savefig.facecolor':'white',
                     'axes.edgecolor':'#222222','axes.linewidth':1.1})

base=os.environ.get("EARS_BASE", ".")
ml=os.path.join(base,"ML_Data"); dsd=os.path.join(base,"Data_sources")
OUT=os.path.join(base,"Final_Lineament_Products"); os.makedirs(OUT,exist_ok=True)
H,W=400,300; CELL=0.05; LON_MIN,LON_MAX=30.,45.; LAT_N,LAT_S=15.,-5.
R_EARTH=6371.0088; SEED=42; POS_R,EXCL_R,BG_RATIO=5.5,40.0,4
SEIS_SIGMA_KM=30; SEIS_TRUNCATE=4.0; VOLC_PROX_KM=100.0; WINDOW_PCT=99.0
BOOT_B=500; BOOT_BLOCK_DEG=1.0
TIT,LAB,TICK,VAL=24,22,18,18; HT,HT_AX,CELLT,LEG=17,16,15,16
CB_LAB,CB_TICK,BOX=18,15,15

WARM=LinearSegmentedColormap.from_list('warm_gold',
    ['#2a160a','#4a2a10','#7d4715','#b97e1d','#e0a821','#f6c92a','#ffe45c'],N=256)
WARM.set_bad('#efe3cf')
GSEQ=LinearSegmentedColormap.from_list('prosp_green',
    ['#f7fbf3','#cdeccd','#8fce93','#3f9d63','#1f7a4d','#14532d'],N=256)
def _lum(rgb): return 0.299*rgb[0]+0.587*rgb[1]+0.114*rgb[2]

def find(pats,dirs=(OUT,ml,dsd)):
    for d in dirs:
        for p in pats:
            h=sorted(glob.glob(os.path.join(d,p)))
            if h: return h[0]
    return None
def ll_to_xyz(lon,lat):
    lon=np.radians(np.asarray(lon,float)); lat=np.radians(np.asarray(lat,float))
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
def make_rf():
    return RandomForestClassifier(300,max_depth=None,min_samples_leaf=1,max_features='sqrt',
                                  class_weight='balanced',random_state=SEED,n_jobs=-1)

# ---------- corrected area-normalised seismicity; EXPLICIT truncation (B13) ----------
def kde_correct():
    q=pd.read_csv(find(["EARS_quakes_shallow.csv"],dirs=(dsd,)))
    qla=next(c for c in q.columns if 'lat' in c.lower()); qlo=next(c for c in q.columns if 'lon' in c.lower())
    g=np.zeros((H,W),'float32')
    ri=np.clip(((LAT_N-q[qla].values)/CELL).astype(int),0,H-1)
    ci=np.clip(((q[qlo].values-LON_MIN)/CELL).astype(int),0,W-1)
    np.add.at(g,(ri,ci),1.0)
    sm=_nd.gaussian_filter(g,sigma=int(round(SEIS_SIGMA_KM/(CELL*111.32))),truncate=SEIS_TRUNCATE)
    dlat=CELL*111.32; lat_c=LAT_N-(np.arange(H)+0.5)*CELL
    dlon=CELL*111.32*np.cos(np.radians(lat_c)); area=(dlat*dlon)[:,None]*np.ones((1,W))
    return (sm/area).astype('float32')          # TRUE events km^-2, zero beyond 4*sigma
seis_corr=kde_correct()
SEIS_SUPPORT_KM=SEIS_TRUNCATE*SEIS_SIGMA_KM

# ---------- locked loader ----------
print("Loading locked 14-band stack...")
with rasterio.open(find(["EARS_RF_Predictors_14band.tif","*14band*.tif"])) as s: raw14=s.read().astype('float32')
raw14=np.where(raw14<=-9998,np.nan,raw14)
names14=list(pd.read_csv(find(["EARS_RF_Predictors_manifest.csv"]))['name'])
stack13=np.delete(raw14,names14.index('hf_uncert'),axis=0)
LAYERS=[n.lower() for n in names14 if n!='hf_uncert']; assert len(LAYERS)==13
def pick(pred,what):
    idx=[i for i,n in enumerate(LAYERS) if pred(n)]
    if len(idx)!=1: raise SystemExit(f"cannot resolve '{what}'; LAYERS={LAYERS}")
    return idx[0]
iEL=pick(lambda n:'elev' in n or 'dem' in n,'elevation')
iDV=pick(lambda n:'volc' in n,'dist_volc'); iDQ=pick(lambda n:'quake' in n and 'dist' in n,'dist_quake')
iSE=pick(lambda n:'seis' in n and 'quake' not in n and 'dist' not in n,'seismicity')
iCU=pick(lambda n:'curie' in n,'curie'); iGR=pick(lambda n:'gradient' in n,'gradient')
iHF=pick(lambda n:'heat' in n and 'uncert' not in n,'heatflow'); iMO=pick(lambda n:'moho' in n,'moho')
iSL=pick(lambda n:('line' in n and ('grav' in n or 'sub' in n or 'boug' in n) and 'surf' not in n)
                   or n in ('sub_lineament','line_grav'),'sublineament')
top8=[iDV,iDQ,iSE,iCU,iGR,iHF,iMO,iSL]
top8_lab=['DistVolc','DistQuake','Seismicity','CurieDepth','Gradient','HeatFlow','Moho','SubLineament']
elev=stack13[iEL]; subsea=np.isfinite(elev)&(elev<0)
lab,_=_nd.label(subsea,structure=np.ones((3,3)))
bl=set(lab[0,:])|set(lab[-1,:])|set(lab[:,0])|set(lab[:,-1]); bl.discard(0)
open_sea=np.isin(lab,list(bl)) if bl else np.zeros((H,W),bool)
om=find(["ocean_mask.npy","land_mask.npy"],dirs=(ml,OUT))
if om is not None:
    _m=np.load(om).astype(bool); _m=_m.reshape(H,W) if _m.size==H*W else _m
    land=_m if float(_m.mean())>0.5 else ~_m
else: land=~(open_sea|(~np.isfinite(elev)))
finite13=np.isfinite(stack13).all(0); valid=land&finite13; n_pool=int(valid.sum())
finite14=np.isfinite(raw14).all(0); n_pool_14=int((land&finite14).sum())
print(f"[mask] modelling pool (13-band finite) = {n_pool:,} | 14-band-finite pool = {n_pool_14:,}")
lonc=LON_MIN+CELL*(np.arange(W)+0.5); latc=LAT_N-CELL*(np.arange(H)+0.5)
LG,BG=np.meshgrid(lonc,latc)
sd=pd.read_csv(find(["EARS_geothermal_sites_ALL.csv","EARS_geothermal_sites.csv"],dirs=(ml,)))
sd.columns=[c.strip() for c in sd.columns]
slo=next(c for c in sd.columns if 'lon' in c.lower()); sla=next(c for c in sd.columns if 'lat' in c.lower())
sd=sd.loc[(sd[slo]>=LON_MIN)&(sd[slo]<=LON_MAX)&(sd[sla]>=LAT_S)&(sd[sla]<=LAT_N)].reset_index(drop=True)
lon_s=sd[slo].astype(float).values; lat_s=sd[sla].astype(float).values; n_sites=len(sd)
chord,nn=cKDTree(ll_to_xyz(lon_s,lat_s)).query(ll_to_xyz(LG.ravel(),BG.ravel()))
d_site=(2*R_EARTH*np.arcsin(np.clip(chord/2,0,1))).reshape(H,W); nn_site=nn.reshape(H,W)
pr,pc=np.where(valid&(d_site<=POS_R)); er,ec=np.where(valid&(d_site>=EXCL_R))
sel=np.random.default_rng(SEED).choice(len(er),size=min(len(er),BG_RATIO*len(pr)),replace=False)
rows=np.concatenate([pr,er[sel]]); cols=np.concatenate([pc,ec[sel]])
y=np.concatenate([np.ones(len(pr),int),np.zeros(len(sel),int)])
sid=np.concatenate([nn_site[pr,pc],-np.ones(len(sel),int)])
w=np.ones(len(y))
for s_ in np.unique(sid[y==1]):
    m=(y==1)&(sid==s_); w[m]=1.0/max(1,int(m.sum()))
Xs=stack13[:,rows,cols].T
ok=np.isfinite(Xs).all(1)
rows,cols,y,w,Xs=rows[ok],cols[ok],y[ok],w[ok],Xs[ok]
n_pos=int((y==1).sum()); n_bg=int((y==0).sum())
print(f"[labels] pos={n_pos} bg={n_bg} total={len(y)} weight_pos={w[y==1].sum():.1f}")
vi=np.argwhere(valid); Xdom=stack13[:,vi[:,0],vi[:,1]].T

# ---------- shared linear window (= Fig. 7c) ----------
SEIS_VMAX=float(np.percentile(seis_corr[seis_corr>0],WINDOW_PCT))
rho,_=spearmanr(stack13[iSE][valid],seis_corr[valid])
print(f"[units] corrected seismicity max={seis_corr.max():.5f}; window 0-{SEIS_VMAX:.5f} evt km-2; "
      f"kernel support 4*sigma={SEIS_SUPPORT_KM:.0f} km; Spearman(legacy,corrected)={rho:.4f}")

# ---------- locked forest + SHAP ----------
print("Fitting locked RF + SHAP...")
rf=make_rf(); rf.fit(Xs,y,sample_weight=w)
expl=shap.TreeExplainer(rf)
rng=np.random.RandomState(SEED); sub=rng.choice(len(Xs),min(200,len(Xs)),replace=False)
SV=expl.shap_interaction_values(Xs[sub])
if isinstance(SV,(list,tuple)): SV=SV[1]
elif isinstance(SV,np.ndarray) and SV.ndim==4: SV=SV[1] if SV.shape[0]==2 else SV[...,1]
M=np.abs(SV).mean(0)
sv_all=expl.shap_values(Xs)
if isinstance(sv_all,list): phif=np.asarray(sv_all[1][:,iDV]).ravel()
elif sv_all.ndim==3:       phif=np.asarray(sv_all[:,iDV,1]).ravel()
else:                      phif=np.asarray(sv_all[:,iDV]).ravel()
d=Xs[:,iDV]; seis_train=seis_corr[rows,cols]

# ---------- (c) synergy STRICTLY on the modelling pool ----------
probs_valid=rf.predict_proba(Xdom)[:,1]
near=d_site[valid]<=VOLC_PROX_KM; act=seis_corr[valid]>0
grp=[near&act,near&(~act),(~near)&act,(~near)&(~act)]
means=[float(probs_valid[gq].mean()) if gq.any() else 0.0 for gq in grp]
ns=[int(gq.sum()) for gq in grp]
cells=np.array(means).reshape(2,2)
base_c=means[3]; add_exp=means[1]+means[2]-base_c; delta=means[0]-add_exp
assert sum(ns)==n_pool, f"A1 VIOLATION: synergy n sum {sum(ns)} != pool {n_pool}"
print(f"[synergy pool] near&act={means[0]:.2f}(n={ns[0]:,}) near&inq={means[1]:.2f}(n={ns[1]:,}) "
      f"far&act={means[2]:.2f}(n={ns[2]:,}) far&inq={means[3]:.2f}(n={ns[3]:,})  sum_n={sum(ns):,} == pool OK")
print(f"[synergy] additive={add_exp:.2f}; observed-additive={delta:+.2f}")

# ---------- B13: 1-deg block bootstrap CI on the interaction contrast ----------
plon=LON_MIN+CELL*(vi[:,1]+0.5); plat=LAT_N-CELL*(vi[:,0]+0.5)
blk=((plon-LON_MIN)//BOOT_BLOCK_DEG).astype(int)+int((LON_MAX-LON_MIN)/BOOT_BLOCK_DEG)*((plat-LAT_S)//BOOT_BLOCK_DEG).astype(int)
pres,blk_rem=np.unique(blk,return_inverse=True); nb=len(pres)
S=np.zeros((4,nb)); C=np.zeros((4,nb))
for g in range(4):
    S[g]=np.bincount(blk_rem[grp[g]],weights=probs_valid[grp[g]],minlength=nb)
    C[g]=np.bincount(blk_rem[grp[g]],minlength=nb)
brng=np.random.default_rng(SEED)
draws=brng.integers(0,nb,size=(BOOT_B,nb))
Ssum=S[:,draws].sum(axis=2); Csum=C[:,draws].sum(axis=2)
good=(Csum>0).all(axis=0)
mb=Ssum[:,good]/Csum[:,good]
db=mb[0]-(mb[1]+mb[2]-mb[3])
ci_lo,ci_hi=np.percentile(db,[2.5,97.5])
print(f"[B13] interaction contrast {delta:+.3f}, 95% block-bootstrap CI [{ci_lo:+.3f}, {ci_hi:+.3f}] "
      f"({BOOT_B} draws, {BOOT_BLOCK_DEG:.0f}-deg blocks, {int(good.sum())} valid)")

# ============================ PLOT (v4 palette, unchanged) ============================
print("Rendering...")
fig,axs=plt.subplots(2,2,figsize=(20.5,15.5)); fig.patch.set_facecolor('white')
ax_a,ax_b,ax_c,ax_d=axs[0,0],axs[0,1],axs[1,0],axs[1,1]
def clean(a):
    for s_ in ('top','right'): a.spines[s_].set_visible(False)
def cell_txt(v):
    s=f"{v:.3f}"; return s[1:] if s.startswith('0') else s

# (a) warm-gold interaction matrix; diagonal '1' on cream
ax=ax_a; n8=len(top8)
Im=M[np.ix_(top8,top8)].copy(); off=Im[~np.eye(n8,dtype=bool)]; vmax_a=float(np.nanpercentile(off,98))
Im_show=Im.copy(); np.fill_diagonal(Im_show,np.nan)
norm_a=PowerNorm(gamma=0.5,vmin=0,vmax=vmax_a)
ax.imshow(Im_show,cmap=WARM,norm=norm_a,aspect='auto')
ax.set_xticks(np.arange(n8)); ax.set_xticklabels(top8_lab,rotation=45,ha='right',fontsize=HT)
ax.set_yticks(np.arange(n8)); ax.set_yticklabels(top8_lab,fontsize=HT_AX)
for i in range(n8):
    for j in range(n8):
        if i==j:
            ax.text(j,i,'1',ha='center',va='center',fontsize=CELLT,color='#6b4a22',fontweight='bold'); continue
        v=Im[i,j]; rgb=WARM(norm_a(v))
        ax.text(j,i,cell_txt(v),ha='center',va='center',fontsize=CELLT,fontweight='bold',
                color='#241206' if _lum(rgb)>0.60 else 'white')
ax.set_xticks(np.arange(-.5,n8,1),minor=True); ax.set_yticks(np.arange(-.5,n8,1),minor=True)
ax.grid(which='minor',color='white',lw=1.3); ax.tick_params(which='both',length=0)
dv=make_axes_locatable(ax); cax=dv.append_axes("right",size="4.0%",pad=0.12)
cba=fig.colorbar(plt.cm.ScalarMappable(cmap=WARM,norm=norm_a),cax=cax)
cba.ax.yaxis.set_major_locator(MaxNLocator(5)); cba.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
cba.outline.set_linewidth(0.5); cba.ax.tick_params(labelsize=CB_TICK,length=1.6,width=0.5,direction='in')
cba.set_label('mean |pairwise SHAP interaction|',fontsize=CB_LAB)
ax.set_title('(a) Pairwise SHAP interaction strength',fontsize=TIT,fontweight='bold',pad=10); clean(ax)

# (b) linear viridis window identical to Fig. 7c
ax=ax_b
zero=seis_train<=0
if zero.any(): ax.scatter(d[zero],phif[zero],c='#b8a894',s=24,alpha=0.55,edgecolors='none',zorder=1)
actv=~zero
if actv.any():
    sc=ax.scatter(d[actv],phif[actv],c=seis_train[actv],cmap='viridis',s=54,alpha=0.92,edgecolors='none',
                  norm=Normalize(0,SEIS_VMAX),zorder=2)
    dvb=make_axes_locatable(ax); cxb=dvb.append_axes("right",size="4.0%",pad=0.12)
    cbb=fig.colorbar(sc,cax=cxb); cbb.outline.set_linewidth(0.5)
    cbb.set_ticks([0.0,SEIS_VMAX]); cbb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    cbb.ax.tick_params(labelsize=CB_TICK,length=1.6,width=0.5,direction='in')
    cbb.set_label('seismicity density (evt km$^{-2}$)',fontsize=CB_LAB)
ev=np.linspace(0,min(500,float(np.percentile(d,99))+30),200)
ker=np.array([np.exp(-0.5*((d-x0)/25.)**2) for x0 in ev])
ty=(ker@phif)/(ker.sum(1)+1e-9)
ax.plot(ev,ty,color='#1a1208',lw=3.2,zorder=5)
ax.axvline(50,color='#7d5a2e',ls=':',lw=1.8,zorder=3)
ax.text(66,0.30,'inflection \u2248 50 km',fontsize=BOX,color='#5a3f1c',ha='left',va='center',
        bbox=dict(boxstyle='round,pad=0.3',fc='white',ec='#b89a6a',lw=1.0,alpha=0.95))
ax.axvline(100,color='#C4595A',ls='--',lw=2.0,zorder=3)
ax.text(116,0.20,'influence zone \u2248 100 km',fontsize=BOX,color='#8a2f30',ha='left',va='center',
        bbox=dict(boxstyle='round,pad=0.3',fc='white',ec='#C4595A',lw=1.0,alpha=0.95))
ax.axhline(0,color='#9a9a9a',ls=':',lw=1.1,zorder=1)
ax.set_xlim(-5,500); ax.set_ylim(-0.35,0.38)
ax.set_xlabel('distance to Holocene volcanoes (km)',fontsize=LAB)
ax.set_ylabel('SHAP value (volcano distance)',fontsize=LAB); ax.tick_params(labelsize=TICK,direction='in')
ax.legend(handles=[Line2D([],[],marker='o',ls='',mfc='#b8a894',mec='none',ms=7,label='no recorded seismicity'),
                   Line2D([],[],color='#1a1208',lw=3.0,label='local mean SHAP')],
          fontsize=LEG,loc='lower right',framealpha=0.95,edgecolor='#cccccc')
ax.set_title('(b) Volcano-distance effect, coloured by seismicity',fontsize=TIT,fontweight='bold',pad=10); clean(ax)

# (c) synergy on the pool; N stated in the title so the figure is self-documenting (A1)
ax=ax_c; vmax_c=max(means)*1.08
im_c=ax.imshow(cells,cmap=GSEQ,vmin=0,vmax=vmax_c,aspect='auto')
ax.set_xticks([0,1]); ax.set_xticklabels(['seismically\nactive (>0)','seismically\ninactive (=0)'],fontsize=HT,fontweight='bold')
ax.set_yticks([0,1]); ax.set_yticklabels([f'\u2264{VOLC_PROX_KM:.0f} km\nvolcanoes',f'>{VOLC_PROX_KM:.0f} km\nvolcanoes'],fontsize=HT_AX,fontweight='bold')
for i in range(2):
    for j in range(2):
        k=i*2+j; t=f'{cells[i,j]:.2f}\n(n={ns[k]:,})'
        ax.text(j,i,t,ha='center',va='center',fontsize=CELLT+4,fontweight='bold',
                color='white' if cells[i,j]>0.5*vmax_c else '#14321f')
ax.set_xticks(np.arange(-.5,2,1),minor=True); ax.set_yticks(np.arange(-.5,2,1),minor=True)
ax.grid(which='minor',color='white',lw=1.5); ax.tick_params(which='both',length=0)
dvc=make_axes_locatable(ax); cxc=dvc.append_axes("right",size="4.0%",pad=0.12)
cbc=fig.colorbar(im_c,cax=cxc); cbc.outline.set_linewidth(0.5)
cbc.ax.yaxis.set_major_locator(MaxNLocator(5)); cbc.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
cbc.ax.tick_params(labelsize=CB_TICK,length=1.6,width=0.5,direction='in'); cbc.set_label('mean prospectivity (pool)',fontsize=CB_LAB)
ax.set_title(f'(c) Heat-source \u00d7 permeability synergy (pool N={n_pool:,})',fontsize=TIT-3,fontweight='bold',pad=10); clean(ax)

# (d) strongest pairs, same warm ramp+norm as (a)
ax=ax_d
iu=np.triu_indices(n8,1); pv=M[np.ix_(top8,top8)][iu]
pairs=sorted(zip(iu[0],iu[1],pv),key=lambda t:-t[2])[:8]
yy=np.arange(len(pairs))[::-1]; vd=[v for _,_,v in pairs]; xm=max(vd)
ax.barh(yy,vd,color=[WARM(norm_a(v)) for v in vd],edgecolor='#3a2410',lw=1.0,height=0.72)
for y_,v in zip(yy,vd): ax.text(v+xm*0.02,y_,f'{v:.3f}',va='center',fontsize=VAL,fontweight='bold',color='#241206')
ax.set_yticks(yy); ax.set_yticklabels([f'{top8_lab[a]} \u00d7 {top8_lab[b]}' for a,b,_ in pairs],fontsize=HT)
ax.set_xlim(0,xm*1.28); ax.set_xlabel('mean |SHAP interaction|',fontsize=LAB)
ax.tick_params(labelsize=TICK,direction='in'); ax.grid(alpha=0.22,axis='x',color='#bbbbbb')
ax.set_title('(d) Strongest pairs (top-8 of panel a)',fontsize=TIT,fontweight='bold',pad=10); clean(ax)

plt.tight_layout(pad=1.7,w_pad=2.6,h_pad=2.8)
png=os.path.join(OUT,'Fig12_SHAP_Synergy_LOCKED_v5.png'); pdf=os.path.join(OUT,'Fig12_SHAP_Synergy_LOCKED_v5.pdf')
plt.savefig(png,dpi=600,bbox_inches='tight',facecolor='white'); plt.savefig(pdf,bbox_inches='tight',facecolor='white')
plt.show()

# ---------- A1 ledger + JSON ----------
n_full=H*W; n_land=int(land.sum()); n_elig_land=int((land&(d_site>=EXCL_R)).sum()); n_elig_valid=int(len(er))
ledger={'full':n_full,'land':n_land,'elig_land':n_elig_land,'pool':n_pool,'pool_14band':n_pool_14,
        'elig_valid':n_elig_valid,'pos':n_pos,'bg':n_bg,'synergy_n':ns,'synergy_sum':sum(ns)}
json.dump({'ledger':ledger,'seis_window_max_evt_km2':round(SEIS_VMAX,6),
           'seis_sigma_km':SEIS_SIGMA_KM,'seis_support_km':SEIS_SUPPORT_KM,
           'spearman_legacy_vs_corrected':round(float(rho),4),
           'synergy_pool':{'near_act':round(means[0],3),'near_quiet':round(means[1],3),
                           'far_act':round(means[2],3),'far_quiet':round(means[3],3),
                           'n':ns,'additive':round(add_exp,3),'observed_minus_additive':round(delta,3),
                           'contrast_ci95':[round(float(ci_lo),3),round(float(ci_hi),3)],
                           'bootstrap':f'{BOOT_B} draws, {BOOT_BLOCK_DEG:.0f}-deg blocks'},
           'top_pairs':[(f'{top8_lab[a]}x{top8_lab[b]}',round(float(v),4)) for a,b,v in pairs]},
          open(os.path.join(OUT,'Fig12_locked_v5.json'),'w'),indent=2)

print("\n================ A1 CELL-COUNT LEDGER ================")
print(f"full grid            : {n_full:,}")
print(f"onshore (land mask)  : {n_land:,}")
print(f"onshore >40 km       : {n_elig_land:,}   <- manuscript '116,030'")
print(f"modelling pool (13)  : {n_pool:,}   <- USE THIS NUMBER EVERYWHERE")
print(f"pool if 14-band fin. : {n_pool_14:,}   <- if ==107,904, that explains the old text number")
print(f"eligible inside pool : {n_elig_valid:,}")
print(f"labels               : pos={n_pos}, bg={n_bg}")
print(f"synergy groups sum   : {sum(ns):,}  (== pool: {sum(ns)==n_pool})")
if n_pool!=107904:
    print(f"*** replace '107,904' by '{n_pool:,}' in Sec.2.7, Sec.3.8, Fig.12 caption and any JSON ***")

print("\n================ FIG 7c PATCH (share this exact window) ================")
print(f"   norm=Normalize(0,{SEIS_VMAX:.6f})  # linear viridis, identical to Fig.12b; ticks [0,{SEIS_VMAX:.6f}], '%.3f'")
print("================ MANUSCRIPT RE-STAMPS (paste verbatim) ================")
print(f"[Sec.2.3 / Table 2 row 12]  ...bivariate Gaussian kernel, {SEIS_SIGMA_KM} km (\u2248{SEIS_SIGMA_KM/111.32:.2f}\u00b0) bandwidth, "
      f"truncated at {SEIS_TRUNCATE:.0f}\u03c3 (\u2248{SEIS_SUPPORT_KM:.0f} km support), normalized by latitude-dependent cell area \u2192 events km\u207b\u00b2.")
print(f"[Sec.2.7 reconciliation]  The analysis grid comprises {n_full:,} cells (300 \u00d7 400). Masking open-marine cells leaves "
      f"{n_land:,} onshore cells, of which {n_elig_land:,} lie more than 40 km from any documented site (the background-eligible pool). "
      f"Requiring all thirteen predictors to be finite defines the modelling pool of {n_pool:,} cells, the single domain used for training, "
      f"spatial evaluation, success\u2013capture, uncertainty mapping and all interpretation diagnostics; {n_pos} positive cells and {n_bg} "
      f"background cells (drawn from the {n_elig_valid:,} eligible cells inside this pool) constitute the labelled sample. The four synergy "
      f"classes of Fig. 12c partition exactly this pool ({ns[0]:,} + {ns[1]:,} + {ns[2]:,} + {ns[3]:,} = {n_pool:,}).")
print(f"[Sec.2.7 synergy definition]  ...seismic activity (seismicity density > 0, i.e. within the truncated Gaussian kernel support "
      f"({SEIS_TRUNCATE:.0f}\u03c3 \u2248 {SEIS_SUPPORT_KM:.0f} km for \u03c3 = {SEIS_SIGMA_KM} km) of at least one catalogued shallow event, versus = 0)...")
print(f"[Sec.3.3]  ...seismicity density (Fig. 7c; 0\u2013{SEIS_VMAX:.3f} events km\u207b\u00b2)...")
print(f"[Sec.3.8]  Mean prospectivity is {means[0]:.2f} for cells within {VOLC_PROX_KM:.0f} km of a volcano that are seismically active "
      f"(n={ns[0]:,}), {means[1]:.2f} within {VOLC_PROX_KM:.0f} km that are inactive (n={ns[1]:,}), {means[2]:.2f} for active cells beyond "
      f"{VOLC_PROX_KM:.0f} km (n={ns[2]:,}), and {means[3]:.2f} for distal inactive cells (n={ns[3]:,}). Taking the last as baseline, proximity "
      f"adds {means[1]-base_c:.2f} and seismicity adds {means[2]-base_c:.2f}, so the additive expectation is {add_exp:.2f}; the observed "
      f"{means[0]:.2f} exceeds it by {delta:+.2f} (95% block-bootstrap CI [{ci_lo:+.2f}, {ci_hi:+.2f}]).")
print(f"[Sec.4.2 / Conclusions]  ...mean prospectivity {means[0]:.2f} where both coincide, against an additive expectation of {add_exp:.2f} "
      f"(interaction contrast {delta:+.2f}, 95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]; Fig. 12c).")
print(f"[Sec.4.4]  ...seismicity is smoothed with a {SEIS_SIGMA_KM} km kernel (truncated at {SEIS_TRUNCATE:.0f}\u03c3)...")
print(f"[Fig.12 caption (c)]  Mean prospectivity by volcano proximity and seismic activity over the {n_pool:,}-cell modelling pool "
      f"(class counts sum to {n_pool:,}).")
print("[Sec.3.8 / panel d]  strongest pairs: "+", ".join(f"{top8_lab[a]}\u00d7{top8_lab[b]} ({v:.3f})" for a,b,v in pairs)+".")
print("Saved:",png,pdf,sep="\n  ")
