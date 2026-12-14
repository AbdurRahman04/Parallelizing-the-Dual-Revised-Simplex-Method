import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from archive_data import D, gm
from selector import *
plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.3,"figure.dpi":150,"savefig.bbox":"tight"})
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","figures")+os.sep
os.makedirs(OUT, exist_ok=True)
cols=dict(hsol="#1f3b73",pami1="#e07b00",pami8="#2a9d8f",sip8="#b5179e")
lab=dict(hsol="HSOL",pami1="PAMI 1",pami8="PAMI 8",sip8="SIP 8")
def profile(ax,T,title,xmax=5):
    M=np.vstack([T[c].values for c in cols]).astype(float); M[~np.isfinite(M)]=np.inf
    best = M.min(axis=0)
    R = np.divide(M, best, out=np.full_like(M, np.inf), where=np.isfinite(best))
    xs = np.linspace(1, xmax, 800)
    for k,c in enumerate(cols): ax.step(xs,[100*np.mean(R[k]<=x) for x in xs],where="post",color=cols[c],label=lab[c],lw=1.8)
    ax.set_xlim(1,xmax); ax.set_ylim(0,102); ax.set_xlabel("performance ratio $\\tau$ (time / best time)"); ax.set_ylabel("% of models within $\\tau$"); ax.set_title(title); ax.legend(loc="lower right")
P=D[["p_hsol","p_pami1","p_pami8","p_sip8"]].copy(); P.columns=list(cols)
A=D[["a_hsol","a_pami1","a_pami8","a_sip8"]].copy(); A.columns=list(cols)
# ---- Fig 1: performance profiles
fig,ax=plt.subplots(1,2,figsize=(9.2,3.4),sharey=True)
profile(ax[0],P,"Published (Huangfu \\& Hall, Table 4), 30 models"); profile(ax[1],A,"Reproduction, 30 models (TO = failure)")
ax[1].set_ylabel(""); plt.tight_layout(); plt.savefig(OUT+"fig_profiles.pdf"); plt.savefig(OUT+"fig_profiles.png"); plt.close()
# ---- Fig 2: per-model PAMI8 speedup, published vs archive (+ parity)
sp_p=(P.hsol/P.pami8); sp_a=(A.hsol/A.pami8)
d=pd.DataFrame({"pub":sp_p,"arc":sp_a}).dropna().sort_values("pub")
fig,ax=plt.subplots(1,2,figsize=(9.6,4.6),gridspec_kw=dict(width_ratios=[1.25,1]))
y=np.arange(len(d)); ax[0].barh(y+.2,d.pub,.4,color="#999999",label="published"); ax[0].barh(y-.2,d.arc,.4,color=cols["pami8"],label="archive")
ax[0].axvline(1,color="k",lw=1); ax[0].set_yticks(y); ax[0].set_yticklabels(d.index,fontsize=6.5); ax[0].set_xlabel("speedup of PAMI 8 over HSOL"); ax[0].legend(loc="lower right"); ax[0].set_title("Per-model speedup (29 models)")
ax[1].loglog(d.pub,d.arc,"o",color=cols["pami8"],ms=4); lim=[0.25,3]; ax[1].plot(lim,lim,"k--",lw=1); ax[1].axhline(1,color="gray",lw=.8); ax[1].axvline(1,color="gray",lw=.8)
rho=spearmanr(d.pub,d.arc)[0]; ax[1].set_xlim(lim); ax[1].set_ylim(lim); ax[1].set_xlabel("published speedup"); ax[1].set_ylabel("archive speedup"); ax[1].set_title(f"Parity plot (Spearman $\\rho$ = {rho:.2f})")
plt.tight_layout(); plt.savefig(OUT+"fig_speedup_per_model.pdf"); plt.savefig(OUT+"fig_speedup_per_model.png"); plt.close()
print("Spearman pub vs arc PAMI8 speedup:",round(rho,3),"n",len(d))
# ---- Fig 4: selection study
idx=eligible(); T=A.copy(); T.columns=["hsol","pami1","pami8","sip8"]
best=T.loc[idx,["hsol","pami8","sip8"]].min(axis=1)
methods=[("HSOL",1.0),("PAMI 1",gm(T.loc[idx,"hsol"]/T.loc[idx,"pami1"])),("PAMI 8",gm(T.loc[idx,"hsol"]/T.loc[idx,"pami8"])),("SIP 8",gm(T.loc[idx,"hsol"]/T.loc[idx,"sip8"])),("Heuristic selector",1.0),("Hindsight oracle",gm(T.loc[idx,"hsol"]/best))]
fig,ax=plt.subplots(1,2,figsize=(9.4,3.5),gridspec_kw=dict(width_ratios=[1,1.35]))
ax[0].barh([m for m,_ in methods][::-1],[v for _,v in methods][::-1],color=["#bbbbbb","#1f3b73","#b5179e","#2a9d8f","#e07b00","#1f3b73"][::-1][:6])
for i,(m,v) in enumerate(methods[::-1]): ax[0].text(v+.01,i,f"{v:.3f}",va="center",fontsize=8)
ax[0].axvline(1,color="k",ls=":"); ax[0].set_xlim(0,1.25); ax[0].set_xlabel("geometric-mean speedup over HSOL (27 models)"); ax[0].set_title("Selector vs. fixed solvers")
g=(T.loc[idx,"hsol"]/best).sort_values(ascending=False)
ax[1].bar(range(len(g)),g.values,color=["#2a9d8f" if v>1 else "#bbbbbb" for v in g.values]); ax[1].axhline(1,color="k",lw=1)
ax[1].set_xticks(range(len(g))); ax[1].set_xticklabels(g.index,rotation=90,fontsize=6.5); ax[1].set_ylabel("HSOL time / best-of-three time"); ax[1].set_title("Headroom per model: only 3 models can gain")
plt.tight_layout(); plt.savefig(OUT+"fig_selection.pdf"); plt.savefig(OUT+"fig_selection.png"); plt.close()
print("headroom>1:",g[g>1].round(3).to_dict())
# ---- Fig 5: model speedup vs effective cores + measured markers
import pami_py as pp
kinds=["random","setcover","blocky"]; rng=np.random.default_rng(2024); specs=[]
for i in range(30):
    m=int(rng.integers(60,160)); specs.append((kinds[i%3],m,int(m*rng.uniform(1.3,2.2)),float(rng.uniform(0.05,0.2)),100+i))
LPS=[pp.make_covering_lp(m,n,dens,seed,kind) for kind,m,n,dens,seed in specs]
SER=[pp.dual_simplex(a,b,c,"serial") for a,b,c in LPS]; PAM=[pp.dual_simplex(a,b,c,"pami",psi=0.95) for a,b,c in LPS]
Ps=[1,2,3,4,6,8,12,16]; res={}
fig,ax=plt.subplots(figsize=(5.4,3.6))
for eff,ls,mk in [(1.0,"-","o"),(0.5,"--","s")]:
    v=[gm([pp.time_serial(s["iters"])/pp.time_pami(r["majors"],p,eff) for r,s in zip(PAM,SER)]) for p in Ps]; res[("pami",eff)]=v
    ax.plot(Ps,v,ls,marker=mk,color=cols["pami8"],label=f"PAMI model, EFF={eff}")
for eff,ls,mk in [(1.0,"-","o"),(0.5,"--","s")]:
    Pq=[p for p in Ps if p>=4]; v=[gm([pp.time_serial(s["iters"])/pp.time_sip(s["iters"],p,eff) for s in SER]) for p in Pq]
    ax.plot(Pq,v,ls,marker=mk,color=cols["sip8"],label=f"SIP model, EFF={eff}")
ax.scatter([8],[1.51],marker="*",s=140,color="k",zorder=5,label="published PAMI 8 (1.51)")
ax.scatter([8],[0.618],marker="X",s=90,color="red",zorder=5,label="archive PAMI 8 (0.618)")
ax.scatter([1],[0.631],marker="X",s=60,color="orange",zorder=5,label="archive PAMI 1 (0.631)")
ax.axhline(1,color="gray",lw=.8); ax.set_xscale("log",base=2); ax.set_xlabel("processors $P$ (effective cores)"); ax.set_ylabel("speedup over serial dual simplex"); ax.legend(fontsize=6.5,loc="upper left"); ax.set_title("Modelled speedup vs. core count")
plt.tight_layout(); plt.savefig(OUT+"fig_model_cores.pdf"); plt.savefig(OUT+"fig_model_cores.png"); plt.close()
print("model PAMI (eff1.0):",dict(zip(Ps,np.round(res[('pami',1.0)],2)))); print("model PAMI (eff0.5):",dict(zip(Ps,np.round(res[('pami',0.5)],2))))
# ---- hyper-sparsity correlation (published vs archive)
for nm,sp in [("published",sp_p),("archive",sp_a)]:
    s=sp.dropna(); print(nm,"PAMI8 speedup vs ftran%:",round(spearmanr(D.loc[s.index,"ftran_pct"],s)[0],2),"vs btran%:",round(spearmanr(D.loc[s.index,"btran_pct"],s)[0],2))
print("headline model p1/hsol:",round(gm([pp.time_serial(s['iters'])/pp.time_pami(r['majors'],1,1.0) for r,s in zip(PAM,SER)]),3))
