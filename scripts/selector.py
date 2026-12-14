import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_data import *
SOLV = ["hsol","pami8","sip8"]
FAMILY = {}
for p in D.index:
    f = p
    if p.startswith("fome"): f="fome"
    elif p.startswith("pds"): f="pds"
    elif p.startswith("stormG2"): f="stormG2"
    elif p.startswith("watson"): f="watson"
    elif p in ("nug12","qap12"): f="nug_qap"
    FAMILY[p]=f
def features(df):
    m,n,k = df.rows.astype(float), df.cols.astype(float), df.nnz.astype(float)
    return pd.DataFrame({"m":m,"n":n,"k":k,"n/m":n/m,"k/(mn)":k/(m*n)})
def eligible(src="a"):
    ok = D[["a_hsol","a_pami1","a_pami8","a_sip8"]].notna().all(axis=1)
    ok &= D.index != "sgpf5y6"      # objective-disagreement model (Section 5 of the report)
    return D.index[ok]
GAIN_RULE = lambda g: np.log(1 + g)          # split must give a speed-up of >= 1+g over the best constant rule (default g = 3 %)
def fit(train, T, F, min_leaf=4, min_gain=0.03):
    """one binary split x_j <= a, each branch -> solver with the smallest mean log time; constant rule is a candidate."""
    L = np.log(T.loc[train, SOLV])
    best_const = L.mean().idxmin(); base = L[best_const].mean()
    best = dict(rule=("const", best_const), score=base)
    for j in F.columns:
        v = np.sort(F.loc[train, j].unique())
        for a in (v[:-1]+v[1:])/2:
            lo = train[F.loc[train, j] <= a]; hi = train[F.loc[train, j] > a]
            if len(lo) < min_leaf or len(hi) < min_leaf: continue
            sl, sh = L.loc[lo].mean().idxmin(), L.loc[hi].mean().idxmin()
            score = (L.loc[lo, sl].sum() + L.loc[hi, sh].sum()) / len(train)
            if score < best["score"] and (base - score) >= GAIN_RULE(min_gain):
                best = dict(rule=(j, a, sl, sh), score=score)
    return best["rule"]
def apply(rule, F, idx):
    if rule[0] == "const": return pd.Series(rule[1], index=idx)
    j, a, sl, sh = rule
    return pd.Series(np.where(F.loc[idx, j] <= a, sl, sh), index=idx)
def loo_family(T, F, idx):
    fam = pd.Series({p: FAMILY[p] for p in idx}); choice = pd.Series(index=idx, dtype=object)
    for f in fam.unique():
        te = idx[fam.values == f]; tr = idx[fam.values != f]
        choice.loc[te] = apply(fit(tr, T, F), F, te)
    return choice, fam.nunique()
if __name__ == "__main__":
    idx = eligible()
    F = features(D)
    # --- submitted-archive times
    T = D[["a_hsol","a_pami1","a_pami8","a_sip8"]].copy(); T.columns=["hsol","pami1","pami8","sip8"]
    ch, nf = loo_family(T, F, idx)
    print("eligible:", len(idx), "folds:", nf)
    print("choices (archive-trained):", ch.value_counts().to_dict())
    sel = pd.Series({p: T.loc[p, ch[p]] for p in idx})
    print("GM seconds: hsol %.3f pami1 %.3f pami8 %.3f sip8 %.3f selector %.3f" % tuple(gm(x) for x in [T.loc[idx,"hsol"],T.loc[idx,"pami1"],T.loc[idx,"pami8"],T.loc[idx,"sip8"],sel]))
    best = T.loc[idx, SOLV].min(axis=1); print("oracle GM %.3f, speedup %.3f" % (gm(best), gm(T.loc[idx,"hsol"])/gm(best)))
    print("speedup over hsol: pami1 %.3f pami8 %.3f sip8 %.3f" % tuple(gm(T.loc[idx,"hsol"]/T.loc[idx,c]) for c in ["pami1","pami8","sip8"]))
    print("faster than hsol:", {c:int((T.loc[idx,c]<T.loc[idx,"hsol"]).sum()) for c in ["pami1","pami8","sip8"]}, "oracle:", int((best<T.loc[idx,"hsol"]).sum()))
    print("matches fastest:", int((pd.Series({p: T.loc[p,SOLV].idxmin() for p in idx})==ch).sum()), "of", len(idx))
    wins = {p:T.loc[p,SOLV].idxmin() for p in idx if T.loc[p,SOLV].idxmin()!="hsol"}; print("non-hsol winners:", wins)
    # --- published times as training source
    P = D[["p_hsol","p_pami1","p_pami8","p_sip8"]].copy(); P.columns=["hsol","pami1","pami8","sip8"]
    chp, _ = loo_family(P, F, idx)
    print("published-trained choices:", chp.value_counts().to_dict())
    sp_pub = gm(pd.Series({p: P.loc[p,"hsol"]/P.loc[p,chp[p]] for p in idx}))
    sp_arc = gm(pd.Series({p: T.loc[p,"hsol"]/T.loc[p,chp[p]] for p in idx}))
    print("published-trained rule: speedup on published times %.3f, on archive times %.3f; always-PAMI8 on published %.3f" % (sp_pub, sp_arc, gm(P.loc[idx,"hsol"]/P.loc[idx,"pami8"])))
