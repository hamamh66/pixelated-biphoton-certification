#!/usr/bin/env python3
"""
Equal-pair-budget comparison of detector families under finite statistics.

A total budget of n detected pairs is split equally between the planes of a
family.  For each plane j with n_j pairs and K_j outcomes (pixel pairs and
outside-aperture outcomes), Hoeffding's inequality with a union bound over all
K = sum_j K_j outcomes gives, with probability at least 1 - delta,
    |f_a - p_a| <= eps_j = sqrt( ln(2K/delta) / (2 n_j) )   for every outcome a.
The exact equality constraints of the compatible set are replaced by these
boxes.  The dual of
    min Tr Q  s.t. sigma >= 0, Tr sigma = 1, |Tr(M_a sigma) - f_a| <= eps_a,
                   Q >= 0, sigma^{T_B} + Q >= 0
is
    max  y.f - sum_a eps_a |y_a| + t
    s.t. 0 <= Z <= I,  -Z^{T_B} - sum_a y_a M_a - t I >= 0 ,
and any (y, Z) is repaired to exact feasibility as in biphoton_certification.py.
With probability at least 1 - delta the prepared state lies in the box-
constrained compatible set, so a positive repaired value is a lower bound on
its negativity at confidence 1 - delta (conditional on the declared support).
Records: the expected record f = p, and multinomially sampled records.
"""
import numpy as np, json, os, sys, time
import cvxpy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biphoton_certification as bc

def box_dual(effects, f, eps, N, scs_eps=1e-5, max_iters=50000):
    d = N*N
    if N not in bc._PI_CACHE: bc._PI_CACHE[N] = bc.pt_permutation(N)
    Pi = bc._PI_CACHE[N]
    K = len(effects)
    y = cp.Variable(K); t = cp.Variable()
    Z = cp.Variable((d, d), hermitian=True)
    ZT = cp.reshape(Pi @ cp.vec(Z, order="F"), (d, d), order="F")
    Msum = sum(y[a]*cp.Constant(M) for a, M in enumerate(effects))
    cons = [Z >> 0, np.eye(d) - Z >> 0, -ZT - Msum - t*np.eye(d) >> 0]
    prob = cp.Problem(cp.Maximize(y @ f - eps @ cp.abs(y) + t), cons)
    prob.solve(solver="SCS", verbose=False, eps=scs_eps, max_iters=max_iters)
    yv = np.asarray(y.value, float).reshape(-1); Zv = np.asarray(Z.value)
    # repair: same as bc.validated_dual_bound, with the box penalty
    Zv = 0.5*(Zv + Zv.conj().T); w, V = np.linalg.eigh(Zv)
    Zv = (V*np.clip(w, 0, 1)) @ V.conj().T
    ZT_ = Zv.reshape(N, N, N, N).transpose(0, 3, 2, 1).reshape(d, d)
    S = ZT_ + sum(float(ya)*M for ya, M in zip(yv, effects)); S = 0.5*(S + S.conj().T)
    tt = -np.linalg.eigvalsh(S).max()
    return float(prob.value), prob.status, float(yv @ f - eps @ np.abs(yv) + tt)

CONFIGS = {  # name: (pixels per arm, planes)
    "coarse_two":   (2, ("near", "far")),
    "coarse_three": (2, ("near", "intermediate", "far")),
    "fine_two":     (6, ("near", "far")),
}

def run(N=8, ratio=4.0, ap=1.5, budgets=(1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 1e8), etas=(1.0, 0.5),
        delta=0.01, n_samples=2, seed=1):
    rng = np.random.default_rng(seed)
    c, w0, captured, lam, rho, rho_sep = bc.source_state(N, ratio)
    out = dict(N=N, ratio=ratio, aperture=ap, delta=delta, bound="Hoeffding + union bound",
               split="equal pairs per plane", rows=[])
    path = os.path.join(bc.OUT, "finite_budget_N8" + "".join(f"_eta{e:g}" for e in etas) + ".json")
    t0 = time.time()
    for name, (npx, planes) in CONFIGS.items():
        edges = np.linspace(-ap, ap, npx + 1)
        fams = {pl: bc.coincidence_family(N, edges, bc.PLANES[pl]) for pl in planes}
        effects = sum((fams[pl] for pl in planes), [])
        K = len(effects)
        for eta in etas:
            r = eta*rho + (1 - eta)*rho_sep
            for n in budgets:
                nj = n/len(planes)
                e = np.sqrt(np.log(2*K/delta)/(2*nj))
                eps = np.full(K, e)
                p = np.array([np.real(np.trace(M @ r)) for M in effects])
                recs = [("expected", p)]
                for s in range(n_samples if (n <= 1e6 and eta == 1.0) else 0):
                    f = []
                    for pl in planes:
                        pp = np.array([np.real(np.trace(M @ r)) for M in fams[pl]])
                        pp = np.clip(pp, 0, None); pp /= pp.sum()
                        f.append(rng.multinomial(int(nj), pp)/int(nj))
                    recs.append((f"sample{s}", np.concatenate(f)))
                for lab, f in recs:
                    dv, st, lb = box_dual(effects, f, eps, N)
                    row = dict(config=name, pixels=npx, planes=list(planes), eta=eta, pairs=n,
                               outcomes=K, eps=e, record=lab, dual_solver=dv, status=st,
                               N_lower=lb, N_true=bc.negativity(r, N))
                    out["rows"].append(row)
                    print(f"[{time.time()-t0:6.0f}s] {name:12s} eta={eta} n={n:.0e} eps={e:.2e} {lab:8s} "
                          f"LB={lb:.4f} ({st})", flush=True)
                    json.dump(out, open(path, "w"), indent=1)
    return out

if __name__ == "__main__":
    etas = tuple(float(a) for a in sys.argv[1:]) or (1.0, 0.5)
    run(etas=etas)
