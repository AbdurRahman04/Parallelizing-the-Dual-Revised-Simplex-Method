import numpy as np, math, time

# ---------------------------------------------------------------- test LPs
def make_covering_lp(m, n, density, seed, kind="random"):
    """min c^T x  s.t.  A x >= b, x >= 0  with c > 0, b > 0.  Slack basis is dual feasible."""
    rng = np.random.default_rng(seed)
    mask = rng.random((m, n)) < density
    for i in range(m):                      # every row coverable
        if not mask[i].any():
            mask[i, rng.integers(n)] = True
    for j in range(n):
        if not mask[:, j].any():
            mask[rng.integers(m), j] = True
    if kind == "setcover":                  # 0/1 matrix, unit-ish costs, b = 1  (highly degenerate)
        A = mask.astype(float); b = np.ones(m); c = 1.0 + 0.5 * rng.random(n)
    elif kind == "blocky":                  # weighted entries, wide range of scales
        A = mask * rng.uniform(0.1, 10.0, (m, n)); b = rng.uniform(1, 50, m); c = rng.uniform(1, 20, n)
    else:
        A = mask * rng.uniform(0.5, 5.0, (m, n)); b = rng.uniform(1, 20, m); c = rng.uniform(1, 10, n)
    return A, b, c

# ---------------------------------------------------------------- dual simplex
def dual_simplex(A, b, c, mode="serial", s=8, psi=0.95, refactor=40, max_iter=200000,
                 tol=1e-9, ptol=1e-9, perturb=1e-6, seed=0, adapt="none", recycle=False):
    """
    Dense-inverse dual revised simplex for  min c^T x, A x >= b, x >= 0  written as [A -I][x;sl] = b.
    mode='serial' : textbook dual simplex with dual steepest edge (DSE) pricing        (analogue of hsol)
    mode='pami'   : dual suboptimization = major iteration with up to `s` candidates and
                    minor iterations controlled by the candidate-quality cutoff `psi` (Sect. 3, Huangfu & Hall)
    Returns dict with iteration counts and the (major, minor) structure needed by the cost model.
    """
    m, n = A.shape
    N = n + m
    Af = np.hstack([A, -np.eye(m)])
    rng = np.random.default_rng(seed)
    cf = np.concatenate([c * (1 + perturb * rng.random(n)), np.zeros(m)])      # cost perturbation vs. dual degeneracy
    basis = np.arange(n, N)
    isb = np.zeros(N, bool); isb[basis] = True
    Binv = -np.eye(m)
    xB = Binv @ b
    d = cf.copy()
    w = np.ones(m)
    iters = 0; majors = []; since_refactor = 0
    carry = {}                                    # recycle=True: btran rows of unused candidates kept up to date
    s_cur, psi_cur = s, psi                      # adapt = 'none' | 's' | 'psi' | 'both'  (extension heuristics)
    status = "optimal"

    def refactor_now():
        nonlocal Binv, xB, d, w
        B = Af[:, basis]
        Binv = np.linalg.inv(B)
        xB = Binv @ b
        y = cf[basis] @ Binv
        d = cf - y @ Af
        d[basis] = 0.0
        w = np.einsum("ij,ij->i", Binv, Binv)

    def ratio_test(rho, isb_now):
        ar = rho @ Af
        cand = (~isb_now) & (ar < -ptol)
        if not cand.any():
            return None, ar
        idx = np.where(cand)[0]
        ratios = np.maximum(d[idx], 0.0) / -ar[idx]
        rmin = ratios.min()
        near = idx[ratios <= rmin + 1e-12]
        q = near[np.argmax(-ar[near])]              # largest |pivot| among ties
        return q, ar

    while iters < max_iter:
        delta = np.maximum(-xB, 0.0)
        feas_mask = delta > tol
        if not feas_mask.any():
            break
        att = np.where(feas_mask, delta * delta / w, -1.0)
        # ---------------------------------------------------------------- serial
        if mode == "serial":
            p = int(np.argmax(att))
            rho = Binv[p].copy()
            q, ar = ratio_test(rho, isb)
            if q is None:
                status = "infeasible"; break
            pivots = [(p, q, rho, ar)]
            majors.append((1, 1, 1))
            d_updates = False
        # ---------------------------------------------------------------- pami
        else:
            k = min(s_cur, int(feas_mask.sum()))
            P = list(np.argsort(-att)[:k])
            fresh = sum(1 for i in P if i not in carry)          # btrans that must really be computed
            rho = {i: (carry[i] if i in carry else Binv[i].copy()) for i in P}
            T = list(P)                                          # all tracked rows (updated even after being dropped)
            init_att = {i: math.sqrt(att[i]) for i in P}
            xP = {i: xB[i] for i in P}
            isb_t = isb.copy()
            tb = basis.copy()                         # tentative basis during minor iterations
            pivots = []
            first = True
            s_actual = len(P)
            while P:
                cur = {}
                for i in P:
                    wi = float(rho[i] @ rho[i])
                    cur[i] = max(-xP[i], 0.0) / math.sqrt(wi)
                if not first:
                    P = [i for i in P if cur[i] > 0 and cur[i] >= psi_cur * init_att[i]]
                    if not P:
                        break
                p = max(P, key=lambda i: cur[i])
                q, ar = ratio_test(rho[p], isb_t)
                if q is None:
                    status = "infeasible"; break
                apq = ar[q]
                pivots.append((p, q, None, ar))
                # minor update
                trk = T if recycle else P
                aiq = {i: rho[i] @ Af[:, q] for i in trk}
                t = xP[p] / apq
                for i in P:
                    xP[i] -= t * aiq[i]
                for i in trk:
                    if i != p:
                        rho[i] = rho[i] - (aiq[i] / apq) * rho[p]
                if p in T: T.remove(p)
                th = d[q] / apq
                d -= th * ar
                d[q] = 0.0
                isb_t[q] = True
                isb_t[tb[p]] = False; tb[p] = q          # row p now holds the entering variable
                P.remove(p)
                first = False
            if status == "infeasible":
                break
            majors.append((s_actual, len(pivots), fresh if recycle else s_actual))
            carry = {i: rho[i] for i in T} if recycle else {}
            d_updates = True
            u = len(pivots) / max(s_actual, 1)           # utilisation of the candidate set
            if adapt in ("s", "both"):
                if u >= 0.75: s_cur = min(16, s_cur * 2)
                elif u <= 0.35: s_cur = max(4, s_cur // 2)
            if adapt in ("psi", "both"):
                if u <= 0.35: psi_cur = max(0.6, psi_cur - 0.05)
                elif u >= 0.75: psi_cur = min(0.99, psi_cur + 0.02)
        # ---------------------------------------------------------------- (major) update
        for (p, q, rho_p, ar) in pivots:
            aq = Binv @ Af[:, q]
            rho_c = Binv[p].copy()
            tau = Binv @ rho_c
            apq = aq[p]
            t = xB[p] / apq
            xB -= t * aq
            xB[p] = t
            if not d_updates:                       # serial: update duals here; pami did it in the minors
                th = d[q] / apq
                d -= th * ar
                d[q] = 0.0
            r = aq / apq
            wp = w[p]
            w = w - 2 * r * tau + r * r * wp
            w[p] = wp / (apq * apq)
            np.maximum(w, 1e-4, out=w)
            newrow = rho_c / apq
            Binv -= np.outer(aq, newrow)
            Binv[p] = newrow
            leaving = basis[p]
            isb[leaving] = False; isb[q] = True; basis[p] = q
            iters += 1; since_refactor += 1
        if since_refactor >= refactor:
            refactor_now(); since_refactor = 0; carry = {}
    obj = float(cf[basis] @ xB)
    x = np.zeros(N); x[basis] = xB
    return dict(status=status, iters=iters, majors=majors, obj=obj, x=x[:n],
                btrans=sum(m_[2] for m_ in majors), nmajor=len(majors))


# ---------------------------------------------------------------- cost model (weights = Table 1 of the paper)
W = dict(invert=13.3, upd_factor=2.3, chuzr=2.9, btran=8.7, spmv=18.4, chuzc1=7.3, chuzc2=1.5,
         ftran=10.8, ftran_dse=26.4, upd_dual=1.6, upd_primal=1.6, upd_weight=1.6)   # 4.8% split equally (assumption); no BFRT in our LPs

def _lpt(tasks, P):
    """makespan of independent tasks on P identical processors (longest-processing-time-first)."""
    loads = [0.0] * P
    for t in sorted(tasks, reverse=True):
        i = loads.index(min(loads)); loads[i] += t
    return max(loads)

def time_serial(iters):
    return iters * sum(W.values())

def time_pami(majors, P, eff=1.0, inv_hidden=0.0):
    """Modelled time of a pami run. eff<1 models memory-bound data-parallel loops (speedup P*eff instead of P)."""
    dp = P * eff if P > 1 else 1.0
    T = 0.0
    for mj in majors:
        s_i, t_i = mj[0], mj[1]
        fresh_i = mj[2] if len(mj) > 2 else s_i
        T += W["chuzr"] / dp
        T += math.ceil(fresh_i / P) * W["btran"]                               # minor initialisation (task parallel)
        for k in range(t_i):                                                    # minor iterations
            T += (W["spmv"] + W["chuzc1"]) / dp + W["chuzc2"] + W["upd_dual"] / dp
            T += 0.1 * W["btran"] * max(s_i - k - 1, 0) / dp                   # APF update of remaining btran rows
        T += _lpt([W["ftran"]] * t_i + [W["ftran_dse"]] * t_i, P)             # major update: 2t task-parallel ftrans
        T += 0.02 * (W["ftran"] + W["ftran_dse"]) * t_i * (t_i - 1) / 2        # serial PF 'update part'
        T += t_i * (W["upd_primal"] + W["upd_weight"]) / dp
        T += t_i * (W["upd_factor"] + (1 - inv_hidden) * W["invert"] + inv_hidden * W["invert"] / dp)   # serial CFT + reinversion (inv_hidden = share parallelised/overlapped)
    return T

def time_sip(iters, P, eff=1.0, inv_hidden=0.0):
    dp = P * eff if P > 1 else 1.0
    dp_s = max(P - 1, 1) * (eff if P > 1 else 1.0)                              # one processor busy with ftran-dse
    per = (W["chuzr"] + W["btran"]
           + max(W["ftran_dse"], (W["spmv"] + W["chuzc1"]) / dp_s + W["chuzc2"] + max(W["ftran"], W["upd_dual"]))
           + (W["upd_primal"] + W["upd_weight"]) / dp + W["upd_factor"] + (1 - inv_hidden) * W["invert"] + inv_hidden * W["invert"] / dp)
    return iters * per
