"""Recompute the recorded HSOL comparisons from the packaged run data."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_data import CONFIGURATIONS, D, gm, medians, optimal, runs
from selector import *
from scipy.stats import spearmanr
print("== Archive coverage ==")
print(len(runs), "runs", runs.status.value_counts().to_dict())
print("Combination counts:", runs.groupby(["model", "configuration"]).size().value_counts().to_dict())
print("== Geometric mean speedups ==")
for num, den in [("pami1","hsol"),("pami8","pami1"),("pami8","hsol"),("sip8","hsol")]:
    d = D[[f"a_{num}", f"a_{den}"]].dropna(); idx = d.index
    print(f"{num}/{den}: pairs={len(d)} published(all30)={gm(D['p_'+den]/D['p_'+num]):.3f} matched-published={gm(D.loc[idx,'p_'+den]/D.loc[idx,'p_'+num]):.3f} "
          f"archive={gm(d['a_'+den]/d['a_'+num]):.3f} faster-than-baseline={(d['a_'+num]<d['a_'+den]).sum()}")
print("== time ratio archive/published ==")
for c in ["hsol","pami1","pami8","sip8"]:
    d = D[[f"a_{c}", f"p_{c}"]].dropna(); print(c, len(d), round(gm(d['a_'+c]/d['p_'+c]), 3))
print("== solver selection (27 eligible models, leave-one-family-out) ==")
idx = eligible(); F = features(D)
T = D[["a_hsol","a_pami1","a_pami8","a_sip8"]].copy(); T.columns = ["hsol","pami1","pami8","sip8"]
ch, nf = loo_family(T, F, idx); best = T.loc[idx, SOLV].min(axis=1)
print("models", len(idx), "folds", nf, "choices", ch.value_counts().to_dict())
print("GM seconds:", {c: round(gm(T.loc[idx, c]), 3) for c in T.columns}, "oracle", round(gm(best), 3), "oracle speedup", round(gm(T.loc[idx,'hsol'])/gm(best), 3))
P = D[["p_hsol","p_pami1","p_pami8","p_sip8"]].copy(); P.columns = T.columns
chp, _ = loo_family(P, F, idx)
print("published-trained choices", chp.value_counts().to_dict(),
      "speedup on published %.3f / on archive %.3f / always-PAMI8 on published %.3f" % (
      gm(pd.Series({p: P.loc[p,'hsol']/P.loc[p,chp[p]] for p in idx})), gm(pd.Series({p: T.loc[p,'hsol']/T.loc[p,chp[p]] for p in idx})), gm(P.loc[idx,'hsol']/P.loc[idx,'pami8'])))
Tp = T.fillna(3600.0); idx2 = Tp.index[Tp.index != "sgpf5y6"]; ch2, _ = loo_family(Tp, F, idx2)
print("3600-s penalty variant:", len(idx2), "models; PAMI8 %.3f SIP8 %.3f selector choices %s" % (gm(Tp.loc[idx2,'hsol']/Tp.loc[idx2,'pami8']), gm(Tp.loc[idx2,'hsol']/Tp.loc[idx2,'sip8']), ch2.value_counts().to_dict()))
print("== exploratory: PAMI 8 speedup vs hyper-sparsity (29 matched models) ==")
d = D[["a_hsol","a_pami8"]].dropna(); sa = d.a_hsol/d.a_pami8; sp = D.loc[d.index,"p_hsol"]/D.loc[d.index,"p_pami8"]; hs = D.loc[d.index,"hyper_sparse"]
print("Spearman published vs archive per-model speedup: %.3f (p=%.2f)" % spearmanr(sp, sa))
for nm, s_ in [("published", sp), ("archive", sa)]:
    print(nm, "rho(ftran%%)=%.2f p=%.4f | GM hyper-sparse %.3f (n=%d), dense %.3f (n=%d)" % (*spearmanr(D.loc[d.index,'ftran_pct'], s_), gm(s_[hs]), hs.sum(), gm(s_[~hs]), (~hs).sum()))

print("== Timing and iteration sensitivity ==")
I = medians("iterations")
W = medians("wall_time_s")
idx_wall = W.dropna().index.intersection(idx)
wall_choice, _ = loo_family(W, F, idx_wall)
print("Iteration counts for eligible models:", I.loc[idx].median().to_dict())
print("Complete wall time rows:", len(idx_wall), "selector:", wall_choice.value_counts().to_dict())
for solver in ("pami8", "sip8"):
    print(solver, "wall time speedup", round(gm(W.loc[idx_wall, "hsol"] / W.loc[idx_wall, solver]), 3))
same = I[["pami1", "pami8"]].dropna()
print("Identical PAMI iteration counts:", int(same.pami1.eq(same.pami8).sum()), "of", len(same))
obj = optimal.loc[optimal.model.eq("sgpf5y6")].groupby("configuration").objective.median()
print("sgpf5y6 objectives:", obj.to_dict(), "spread:", obj.max() - obj.min())
