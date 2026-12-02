#!/usr/bin/env python3
"""
Detector-limited identifiability and entanglement certification of a
spatial biphoton in a finite Hermite-Gauss mode basis.

Model
-----
One photon in each of two arms (signal s, idler i), one transverse axis.
Pure source amplitude (double-Gaussian model of collinear SPDC)
    Phi(x_s, x_i) ~ exp(-(x_s + x_i)^2 / (4 sp^2)) exp(-(x_s - x_i)^2 / (4 sc^2)),
expanded in Hermite-Gauss modes HG_n(x; w0) with w0^2 = 2 sp sc, truncated
to N modes per arm.  Lossless paraxial propagation of HG_n to a plane with
Gouy phase zeta multiplies the mode by exp(-i (n+1/2) zeta) and rescales
its width; a quadratic phase factor common to all modes cancels in every
pixel effect.  Pixel widths are expressed in units of the local beam width
w(z), so a detector family is specified by (zeta, pitch/w, aperture/w).

Detector families (POVMs on the two-photon space, each completed by a
no-click/outside-aperture effect)
    coincidence pixels at one plane: effects A_p(zeta) (x) A_q(zeta)
    unions of planes
    local mode-resolved measurements (reference family, informationally
    complete within the one-photon-per-arm sector)

Analysis
    Lambda_F : rho -> (Tr rho M_a)_a   (real-linear map on Hermitian matrices)
    null space / identifiable subspace / singular values of Lambda_F
    compatible set C_F(p) = {sigma >= 0, Tr sigma = 1, Lambda_F sigma = p}
    certified negativity  N_cert = min_{sigma in C_F(p)} N(sigma)
        where N(sigma) = (||sigma^{T_B}||_1 - 1)/2  (convex; SDP)
    N_cert > 0 certifies entanglement from the record p alone;
    N_cert = 0 means a PPT state reproduces the record (inconclusive).

All quantities are exact model predictions (no sampling noise).
"""
import numpy as np, json, sys, time, os
from numpy.polynomial.hermite import hermval
from scipy.special import factorial
import cvxpy as cp
import scipy.sparse as sps

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- modes
def hg(n, x, w):
    """Normalized Hermite-Gauss mode HG_n(x; w) (1D, real)."""
    c = np.zeros(n + 1); c[n] = 1.0
    return ((2 / (np.pi * w**2))**0.25 / np.sqrt(2.0**n * factorial(n))
            * hermval(np.sqrt(2) * x / w, c) * np.exp(-x**2 / w**2))

def source_coeffs(N, sp, sc, ngrid=2001, L=None):
    """Coefficients c[m,n] of Phi in HG(w0) x HG(w0), w0^2 = 2 sp sc."""
    w0 = np.sqrt(2 * sp * sc)
    L = L or 8 * max(sp, sc, w0)
    x = np.linspace(-L, L, ngrid); dx = x[1] - x[0]
    Xs, Xi = np.meshgrid(x, x, indexing="ij")
    Phi = np.exp(-(Xs + Xi)**2 / (4 * sp**2) - (Xs - Xi)**2 / (4 * sc**2))
    Phi /= np.sqrt(np.sum(np.abs(Phi)**2) * dx * dx)
    U = np.array([hg(n, x, w0) for n in range(N)])          # N x ngrid
    c = U @ Phi @ U.T * dx * dx                               # N x N
    captured = np.sum(np.abs(c)**2)
    c /= np.sqrt(captured)
    return c, w0, captured

# ---------------------------------------------------------------- effects
def pixel_overlaps(N, edges, zeta, order=64):
    """One-photon pixel effects A_p (N x N) at Gouy phase zeta.
    edges: pixel boundaries in units of the local beam width w(z).
    Gauss-Legendre quadrature of the given order on each pixel (the integrand
    is a Gaussian times a polynomial of degree <= 2N-2; order 64 is converged
    to machine precision for every pixel width used here)."""
    ph = np.exp(-1j * np.arange(N) * zeta)
    gx, gw = np.polynomial.legendre.leggauss(order)
    effs = []
    for a, bnd in zip(edges[:-1], edges[1:]):
        x = 0.5 * (bnd - a) * gx + 0.5 * (bnd + a); w = 0.5 * (bnd - a) * gw
        U = np.array([hg(n, x, 1.0) for n in range(N)])
        O = (U * w) @ U.T
        O = np.conj(ph)[:, None] * O * ph[None, :]
        effs.append(O)
    S = sum(effs)
    effs.append(np.eye(N) - S)             # outside aperture / no click
    return effs

def verify_povm(effects, tol=1e-10):
    """Check positivity of every effect and completeness; return (min eigenvalue,
    completeness residual).  Raises if the family is not a physical POVM."""
    mineig = min(np.linalg.eigvalsh(0.5 * (M + M.conj().T)).min() for M in effects)
    herm = max(np.abs(M - M.conj().T).max() for M in effects)
    d = effects[0].shape[0]
    resid = np.abs(sum(effects) - np.eye(d)).max()
    if mineig < -tol or resid > tol or herm > tol:
        raise ValueError(f"not a POVM: min eig {mineig:.3e}, completeness residual {resid:.3e}, hermiticity {herm:.3e}")
    return float(mineig), float(resid)

def coincidence_family(N, edges, zeta):
    A = pixel_overlaps(N, edges, zeta)
    return [np.kron(a, b) for a in A for b in A]

def mode_family_local(N):
    """Local one-photon projective measurements: the HG basis and, for every
    mode pair (i<j), two rotated bases (relative phase 0 and pi/2).  The span
    of these projectors is the full N^2-dimensional operator space, so the
    product family on two arms is informationally complete within the sector
    (span{A (x) B} = span{A} (x) span{B})."""
    effs = [np.outer(e, e) for e in np.eye(N, dtype=complex)]
    for i in range(N):
        for j in range(i+1, N):
            for ph in (0.0, np.pi/2):
                B = np.eye(N, dtype=complex)
                B[i, i] = B[j, j] = 1/np.sqrt(2)
                B[i, j] = np.exp(1j*ph)/np.sqrt(2); B[j, i] = -np.exp(-1j*ph)/np.sqrt(2)
                effs += [np.outer(B[:, k], np.conj(B[:, k])) for k in range(N)]
    return effs

# ---------------------------------------------------------------- linear map
def herm_basis(d):
    """Orthonormal real basis of Hermitian d x d matrices (d^2 elements)."""
    B = []
    for i in range(d):
        E = np.zeros((d, d), complex); E[i, i] = 1; B.append(E)
    for i in range(d):
        for j in range(i+1, d):
            E = np.zeros((d, d), complex); E[i, j] = E[j, i] = 1/np.sqrt(2); B.append(E)
            E = np.zeros((d, d), complex); E[i, j] = -1j/np.sqrt(2); E[j, i] = 1j/np.sqrt(2); B.append(E)
    return B

_HBMAT = {}
def hb_matrix(HB):
    key = len(HB)
    if key not in _HBMAT:
        _HBMAT[key] = np.array([np.conj(E).reshape(-1) for E in HB])   # d^2 x d^2
    return _HBMAT[key]

def measurement_matrix(effects, HB):
    """Real matrix L with p = L r, r = coordinates of rho in HB.
    Tr(M E) = <vec(E^*), vec(M^T)> for Hermitian E."""
    Hm = hb_matrix(HB)
    Vm = np.array([M.reshape(-1) for M in effects])                   # K x d^2
    return np.real(Vm @ Hm.T)

def identifiability(L, tol=1e-9):
    s = np.linalg.svd(L, compute_uv=False)
    rank = int(np.sum(s > tol * s[0]))
    return dict(rank=rank, null_dim=L.shape[1] - rank,
                smax=float(s[0]), smin_ident=float(s[rank-1]),
                cond=float(s[0] / s[rank-1]), sv=s[:rank].tolist())

# ---------------------------------------------------------------- SDP
def pt_permutation(N):
    """Permutation matrix Pi with vec(sigma^{T_B}) = Pi vec(sigma) (column-major vec)."""
    d = N * N
    idx = np.arange(d * d).reshape(d, d, order="F")          # idx[row, col]
    rows, cols = [], []
    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l in range(N):
                    # sigma^{T_B}[(i,j),(k,l)] = sigma[(i,l),(k,j)]
                    rows.append(idx[i*N + j, k*N + l]); cols.append(idx[i*N + l, k*N + j])
    return sps.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(d*d, d*d))

_PI_CACHE = {}

def validated_dual_bound(effects, p, N, y, Z):
    """Exactly feasible dual point built from approximate solver duals.

    Dual of  min Tr Q  s.t.  sigma >= 0, Tr sigma = 1, Tr(M_a sigma) = p_a,
                             Q >= 0, sigma^{T_B} + Q >= 0
    is       max  y.p + t   s.t.  0 <= Z <= I,  -Z^{T_B} - sum_a y_a M_a - t I >= 0.
    Given any real y and any Z, projecting Z onto 0 <= Z <= I and choosing
    t = -lambda_max(Z^{T_B} + sum_a y_a M_a) gives a feasible point, hence
    y.p + t is a rigorous lower bound on the minimum (weak duality)."""
    d = N * N
    Z = 0.5 * (Z + Z.conj().T)
    w, V = np.linalg.eigh(Z)
    Z = (V * np.clip(w, 0.0, 1.0)) @ V.conj().T
    ZT = Z.reshape(N, N, N, N).transpose(0, 3, 2, 1).reshape(d, d)
    S = ZT + sum(float(ya) * M for ya, M in zip(y, effects))
    S = 0.5 * (S + S.conj().T)
    t = -np.linalg.eigvalsh(S).max()
    return float(np.dot(y, p) + t)

def dual_certificate(effects, p, N, eps=1e-6, max_iters=100000):
    """Solve the dual SDP directly,
         max  y.p + t   s.t.  Z >= 0,  I - Z >= 0,  -Z^{T_B} - sum_a y_a M_a - t I >= 0,
    then repair the returned point to exact feasibility (validated_dual_bound).
    The repaired value is a rigorous lower bound on min N(sigma) over the
    compatible set, independent of solver accuracy (weak duality)."""
    d = N * N
    if N not in _PI_CACHE: _PI_CACHE[N] = pt_permutation(N)
    Pi = _PI_CACHE[N]
    K = len(effects)
    p = np.asarray(p, float)
    y = cp.Variable(K); t = cp.Variable()
    Z = cp.Variable((d, d), hermitian=True)
    ZT = cp.reshape(Pi @ cp.vec(Z, order="F"), (d, d), order="F")
    Msum = sum(y[a] * cp.Constant(M) for a, M in enumerate(effects))
    cons = [Z >> 0, np.eye(d) - Z >> 0, -ZT - Msum - t * np.eye(d) >> 0]
    prob = cp.Problem(cp.Maximize(y @ p + t), cons)
    prob.solve(solver="SCS", verbose=False, eps=eps, max_iters=max_iters)
    yv = np.asarray(y.value, float).reshape(-1); Zv = np.asarray(Z.value)
    return dict(dual_direct=float(prob.value), status_dual=prob.status,
                N_cert_valid=validated_dual_bound(effects, p, N, yv, Zv))

def certified_negativity(effects, p, N, solver="SCS", eps=1e-5, max_iters=50000):
    """min N(sigma) over sigma >= 0, Tr sigma = 1, Tr(M_a sigma) = p_a.
    Returns primal objective, solver dual objective, a *validated* dual lower
    bound (exactly feasible dual point, see validated_dual_bound), gap,
    residuals, and solver status."""
    d = N * N
    if N not in _PI_CACHE: _PI_CACHE[N] = pt_permutation(N)
    Pi = _PI_CACHE[N]
    A = sps.csr_matrix(np.array([M.T.reshape(-1, order="F") for M in effects]))  # K x d^2
    p = np.asarray(p, float)
    sig = cp.Variable((d, d), hermitian=True)
    Q = cp.Variable((d, d), hermitian=True)
    v = cp.vec(sig, order="F")
    eq = cp.real(A @ v) == p
    psd_pt = cp.reshape(Pi @ v, (d, d), order="F") + Q >> 0
    cons = [sig >> 0, cp.real(cp.trace(sig)) == 1, Q >> 0, psd_pt, eq, cp.imag(A @ v) == 0]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Q))), cons)
    if solver == "SCS":
        prob.solve(solver="SCS", verbose=False, eps=eps, max_iters=max_iters)
    else:
        prob.solve(solver=solver, verbose=False)
    S = sig.value
    out = dict(primal=float(prob.value), status=prob.status)
    try:
        out["dual"] = float(prob.solver_stats.extra_stats["info"]["dobj"])
    except Exception:
        out["dual"] = float("nan")
    out["gap"] = out["primal"] - out["dual"] if np.isfinite(out["dual"]) else float("nan")
    # validated lower bound: direct dual solve + exact feasibility repair
    try:
        dd = dual_certificate(effects, p, N)
        out["N_cert_valid"] = dd["N_cert_valid"]; out["dual_direct"] = dd["dual_direct"]; out["status_dual"] = dd["status_dual"]
    except Exception as e:
        out["N_cert_valid"] = float("nan"); out["valid_error"] = repr(e)[:80]
    if S is not None:
        S = 0.5 * (S + S.conj().T)
        pr = np.array([np.real(np.trace(M @ S)) for M in effects])
        out["eq_residual"] = float(np.abs(pr - p).max())
        out["min_eig_primal"] = float(np.linalg.eigvalsh(S).min())
        out["trace_primal"] = float(np.real(np.trace(S)))
        out["negativity_primal"] = negativity(S, N)
    return out

def negativity(rho, N):
    R = rho.reshape(N, N, N, N).transpose(0, 3, 2, 1).reshape(N*N, N*N)
    ev = np.linalg.eigvalsh(R)
    return float(np.sum(np.abs(ev[ev < 0])))

# ---------------------------------------------------------------- EPR witness
def epr_product(c, N, edges):
    """Pixel-based inferred-variance product Delta(x_s|x_i) Delta(u_s|u_i)
    from near- and far-field coincidence maps (u = p w0/2); the separable
    bound in these units is 1/4.  Standard estimator (pixel centres)."""
    psi = c.reshape(-1); rho = np.outer(psi, np.conj(psi))
    centres = 0.5 * (edges[:-1] + edges[1:]); P = len(centres)
    out = []
    for zeta in (0.0, np.pi/2):
        A = pixel_overlaps(N, edges, zeta)[:-1]
        J = np.array([[np.real(np.trace(np.kron(a, b) @ rho)) for b in A] for a in A])
        J /= J.sum()
        # inferred variance of s given i, averaged over i
        var = 0.0
        for q in range(P):
            w = J[:, q]; pq = w.sum()
            if pq < 1e-12: continue
            m = np.sum(centres * w) / pq
            var += pq * np.sum((centres - m)**2 * w) / pq
        out.append(var)
    return float(np.sqrt(out[0] * out[1])), out

# ---------------------------------------------------------------- main
def source_state(N, ratio):
    sp, sc = np.sqrt(ratio), 1/np.sqrt(ratio)
    c, w0, captured = source_coeffs(N, sp, sc)
    U, s, Vh = np.linalg.svd(c)
    psi = c.reshape(-1); rho = np.outer(psi, np.conj(psi))
    rho_sep = sum(s[k]**2 * np.kron(np.outer(U[:, k], np.conj(U[:, k])),
                                      np.outer(Vh[k], np.conj(Vh[k]))) for k in range(N))
    rho_sep /= np.trace(rho_sep).real
    return c, w0, captured, s**2, rho, rho_sep

PLANES = {"near": 0.0, "intermediate": np.pi/4, "far": np.pi/2}

def families_for(N, edges):
    f = {k: coincidence_family(N, edges, z) for k, z in PLANES.items()}
    f["near+far"] = f["near"] + f["far"]
    f["near+int+far"] = f["near+far"] + f["intermediate"]
    return f

def run_identifiability(N=8, ratio=4.0, pitches=(0.125, 0.25, 0.5, 1.0, 1.5),
                        apertures=(1.5, 2.5, 4.0)):
    HB = herm_basis(N*N)
    loc = identifiability(measurement_matrix(mode_family_local(N), herm_basis(N)))
    res = dict(N=N, ratio=ratio, mode_resolved=dict(local_rank=loc["rank"], local_dim=N*N,
               product_rank=loc["rank"]**2, product_dim=N**4), grid=[])
    print("mode-resolved local rank", loc["rank"], "of", N*N, flush=True)
    for ap in apertures:
        for pitch in pitches:
            if pitch > ap: continue
            npx = int(round(2*ap/pitch)); edges = np.linspace(-ap, ap, npx+1)
            for name, fam in families_for(N, edges).items():
                idn = identifiability(measurement_matrix(fam, HB))
                idn.update(aperture=ap, pitch=pitch, pixels=npx, family=name, n_effects=len(fam))
                res["grid"].append(idn)
                print(f"ident ap={ap} pitch={pitch} {name:13s} rank={idn['rank']}/{N*N*N*N} cond={idn['cond']:.3g}", flush=True)
    json.dump(res, open(os.path.join(OUT, f"identifiability_N{N}.json"), "w"), indent=1)
    return res

def run_certification(N=8, ratio=4.0, pitches=(0.25, 0.5, 1.0, 1.5), apertures=(1.5, 2.5),
                      families=("near+far", "near+int+far"), etas=(1.0, 0.5, 0.0), tag="",
                      etas_extra_families=(1.0,)):
    t0 = time.time()
    c, w0, captured, lam, rho, rho_sep = source_state(N, ratio)
    HB = herm_basis(N*N)
    res = dict(N=N, ratio=ratio, w0=float(w0), captured_weight=float(captured), schmidt=lam.tolist(),
               K=float(1/np.sum(lam**2)), K_exact=0.5*(ratio+1/ratio),
               negativity_source=negativity(rho, N), rows=[])
    for ap in apertures:
        for pitch in pitches:
            if pitch > ap: continue
            npx = int(round(2*ap/pitch))
            if npx > 14: continue            # keeps each SDP below ~450 constraints
            edges = np.linspace(-ap, ap, npx+1)
            fams = families_for(N, edges)
            pov = verify_povm(pixel_overlaps(N, edges, 0.0))
            epr, _ = epr_product(c, N, edges)
            for name in families:
                fam = fams[name]; idn = identifiability(measurement_matrix(fam, HB))
                for eta in (etas if name == families[0] else etas_extra_families):
                    r = eta*rho + (1-eta)*rho_sep
                    p = np.array([np.real(np.trace(M @ r)) for M in fam])
                    assert p.min() >= -1e-12, p.min()
                    res_sdp = certified_negativity(fam, p, N)
                    row = dict(aperture=ap, pitch_nominal=pitch, pitch=2*ap/npx, pixels=npx, family=name, eta=eta,
                               N_true=negativity(r, N), N_cert=max(res_sdp["dual"], 0.0) if np.isfinite(res_sdp["dual"]) else float("nan"),
                               N_cert_valid=res_sdp.get("N_cert_valid"),
                               N_primal=res_sdp["primal"], gap=res_sdp["gap"], eq_residual=res_sdp.get("eq_residual"),
                               min_eig_primal=res_sdp.get("min_eig_primal"), status=res_sdp["status"],
                               rank=idn["rank"], null_dim=idn["null_dim"], cond=idn["cond"],
                               epr_product_pure=epr, povm_min_eig=pov[0], povm_resid=pov[1])
                    res["rows"].append(row)
                    print(f"[{time.time()-t0:6.0f}s] N={N} ap={ap} pitch={row['pitch']:.3f} {name:13s} eta={eta:.2f} "
                          f"N_true={row['N_true']:.4f} dual={row['N_cert']:.4f} valid={row['N_cert_valid']:.4f} primal={row['N_primal']:.4f} gap={row['gap']:.1e} "
                          f"res={row['eq_residual']:.1e} rank={idn['rank']} EPR={epr:.3f} ({row['status']})", flush=True)
                    json.dump(res, open(os.path.join(OUT, f"certification_N{N}{tag}.json"), "w"), indent=1)
    return res

def embed_effect(M, N_small, N_big):
    """Embed an N_small-mode one-photon effect into N_big modes: the pixel
    operator on the larger space is recomputed exactly, not zero-padded."""
    raise NotImplementedError

def run_fixed_record(N_rec=8, N_spaces=(8, 10, 12), ratio=4.0, ap=2.0, pitch=0.5, families=("near+far",)):
    """Hold the record generated by the N_rec-mode source fixed and enlarge the
    admissible state space to N modes (N >= N_rec).  The pixel effects on the
    larger space are the exact pixel operators restricted to N modes; the
    record of the N_rec source is reproduced exactly by its embedding."""
    t0 = time.time()
    c, w0, captured, lam, rho, rho_sep = source_state(N_rec, ratio)
    npx = int(round(2*ap/pitch)); edges = np.linspace(-ap, ap, npx+1)
    out = dict(N_rec=N_rec, ratio=ratio, aperture=ap, pitch=2*ap/npx, pixels=npx,
               N_true_rec=negativity(rho, N_rec), rows=[])
    for name in families:
        fam_rec = families_for(N_rec, edges)[name]
        p = np.array([np.real(np.trace(M @ rho)) for M in fam_rec])
        for N in N_spaces:
            fam = families_for(N, edges)[name]
            verify_povm(pixel_overlaps(N, edges, 0.0))
            # consistency: the embedded N_rec state reproduces p on the N space
            big = np.zeros((N, N), complex); big[:N_rec, :N_rec] = c
            psi = big.reshape(-1); rho_big = np.outer(psi, np.conj(psi))
            p_big = np.array([np.real(np.trace(M @ rho_big)) for M in fam])
            assert np.abs(p_big - p).max() < 1e-10, np.abs(p_big - p).max()
            r = certified_negativity(fam, p, N)
            row = dict(family=name, N_space=N, N_cert=max(r["dual"], 0.0), N_cert_valid=r.get("N_cert_valid"),
                       N_primal=r["primal"], gap=r["gap"], eq_residual=r.get("eq_residual"), status=r["status"])
            out["rows"].append(row)
            print(f"[{time.time()-t0:6.0f}s] fixed record N_rec={N_rec} {name:9s} space N={N}: dual={row['N_cert']:.4f} valid={row['N_cert_valid']:.4f} "
                  f"primal={row['N_primal']:.4f} gap={row['gap']:.1e} ({row['status']})", flush=True)
            json.dump(out, open(os.path.join(OUT, f"fixed_record_N{N_rec}.json"), "w"), indent=1)
    return out

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ident"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if mode == "ident":
        run_identifiability(N=N)
    elif mode == "cert":
        run_certification(N=N)
    elif mode == "fixed":
        run_fixed_record()
    elif mode == "trunc":
        # truncation study: single-plane (near) and two-plane certificates vs N at one geometry
        for n in (4, 6, 8):
            run_certification(N=n, pitches=(0.5,), apertures=(2.0,), families=("near+far", "near"),
                              etas=(1.0,), tag="_trunc")
