#!/usr/bin/env python3
"""Figures for the manuscript from the JSON results (Okabe-Ito palette, fixed order)."""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import biphoton_certification as b

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito, fixed assignment by family
C = {"near": "#0072B2", "far": "#D55E00", "intermediate": "#009E73",
     "near+far": "#CC79A7", "near+int+far": "#E69F00", "true": "#000000", "sep": "#999999"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
                     "axes.edgecolor": "#444444", "lines.linewidth": 1.4, "legend.frameon": False})

# ---------------------------------------------------------------- Fig 1: source and records
def fig_source():
    N = 8; c, w0, cap, lam, rho, rho_sep = b.source_state(N, 4.0)
    x = np.linspace(-3, 3, 241); dx = x[1]-x[0]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    ax[0].bar(np.arange(N), lam, color=C["near"], width=0.7)
    ax[0].set_xlabel("Schmidt index $k$"); ax[0].set_ylabel("$\\lambda_k$")
    ax[0].set_title(f"Schmidt spectrum, $N={N}$, $K={1/np.sum(lam**2):.3f}$", fontsize=8)
    for a, zeta, lab in ((ax[1], 0.0, "near field ($\\zeta=0$)"), (ax[2], np.pi/2, "far field ($\\zeta=\\pi/2$)")):
        ph = np.exp(-1j*np.arange(N)*zeta)
        U = np.array([b.hg(n, x, 1.0) for n in range(N)]) * ph[:, None]     # N x len(x)
        Phi = U.T @ c @ U                                                   # amplitude in scaled coords
        J = np.abs(Phi)**2; J /= J.sum()*dx*dx
        a.imshow(J.T, origin="lower", extent=[-3, 3, -3, 3], cmap="Blues", aspect="equal")
        a.set_xlabel("$\\xi_s$"); a.set_ylabel("$\\xi_i$"); a.set_title(lab, fontsize=8); a.grid(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_source.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: identifiability
def fig_ident():
    f = sorted(glob.glob(os.path.join(RES, "identifiability_N*.json")))
    if not f: return
    d = json.load(open(f[-1])); N = d["N"]; dim = N**4
    rows = d["grid"]; aps = sorted(set(r["aperture"] for r in rows))
    fams = ["near", "far", "intermediate", "near+far", "near+int+far"]
    fig, ax = plt.subplots(2, len(aps), figsize=(7.0, 4.0), sharex=True)
    for j, ap in enumerate(aps):
        for fam in fams:
            rr = sorted([r for r in rows if r["aperture"] == ap and r["family"] == fam], key=lambda r: r["pitch"])
            if not rr: continue
            p = [r["pitch"] for r in rr]
            ax[0, j].plot(p, [r["rank"]/dim for r in rr], "o-", ms=3.5, color=C[fam], label=fam)
            ax[1, j].plot(p, [r["cond"] for r in rr], "o-", ms=3.5, color=C[fam], label=fam)
        ax[0, j].set_title(f"half-aperture $a/w={ap}$", fontsize=8)
        ax[0, j].set_ylim(0, 1.02); ax[1, j].set_yscale("log"); ax[1, j].set_xscale("log")
        ax[1, j].set_xlabel("pixel pitch $\\Delta/w$")
    ax[0, 0].set_ylabel("identifiable fraction $r_{F}/d^2$")
    ax[1, 0].set_ylabel("conditioning $\\kappa_{F}$")
    ax[0, -1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_identifiability.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: certification
def fig_cert():
    f = os.path.join(RES, "certification_N8.json")
    if not os.path.exists(f): return
    d = json.load(open(f)); rows = d["rows"]
    aps = sorted(set(r["aperture"] for r in rows))
    fig, ax = plt.subplots(1, len(aps), figsize=(7.0, 2.6), sharey=True)
    ax = np.atleast_1d(ax)
    for j, ap in enumerate(aps):
        for fam, mk in (("near+far", "o"), ("near+int+far", "s")):
            for eta, ls in ((1.0, "-"), (0.5, "--"), (0.0, ":")):
                rr = sorted([r for r in rows if r["aperture"] == ap and r["family"] == fam and abs(r["eta"]-eta) < 1e-9],
                            key=lambda r: r["pitch"])
                if not rr: continue
                p = [r["pitch"] for r in rr]
                ax[j].plot(p, [r.get("N_cert_valid", r["N_cert"]) for r in rr], mk+ls, ms=4, color=C[fam],
                           label=f"{fam}, $\\eta={eta}$")
                if fam == "near+far":
                    ax[j].plot(p, [r["N_true"] for r in rr], ls, color=C["true"], lw=0.8, alpha=0.6,
                               label=f"true $N$, $\\eta={eta}$")
        ax[j].set_xscale("log"); ax[j].set_xlabel("pixel pitch $\\Delta/w$")
        ax[j].set_title(f"half-aperture $a/w={ap}$", fontsize=8)
    ax[0].set_ylabel("certified negativity $N_{\\rm cert}$")
    ax[-1].legend(fontsize=6, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_certification.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: truncation
def fig_trunc():
    fs = sorted(glob.glob(os.path.join(RES, "certification_N*_trunc.json")))
    if not fs: return
    Ns, near, two, true = [], [], [], []
    for f in fs:
        d = json.load(open(f)); Ns.append(d["N"])
        rn = [r for r in d["rows"] if r["family"] == "near"][0]
        rt = [r for r in d["rows"] if r["family"] == "near+far"][0]
        near.append(rn.get("N_cert_valid", rn["N_cert"])); two.append(rt.get("N_cert_valid", rt["N_cert"])); true.append(rt["N_true"])
    o = np.argsort(Ns); Ns = np.array(Ns)[o]; near = np.array(near)[o]; two = np.array(two)[o]; true = np.array(true)[o]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    w = 0.27; xx = np.arange(len(Ns))
    ax.bar(xx-w, true, w, color=C["true"], label="true $N$ ($N$-mode source)")
    ax.bar(xx, two, w, color=C["near+far"], label="near+far certificate")
    ax.bar(xx+w, near, w, color=C["near"], label="near-only certificate")
    for i in range(len(Ns)):
        ax.text(xx[i]+w, near[i]+0.02, f"{near[i]:.2f}", ha="center", fontsize=6)
    ax.set_xticks(xx); ax.set_xticklabels([f"$N={n}$" for n in Ns]); ax.set_ylabel("negativity")
    ax.set_ylim(0, 1.95); ax.legend(fontsize=6, loc="upper left", ncol=1); ax.set_title("Declared support and the single-plane certificate", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_truncation.pdf")); plt.close(fig)

if __name__ == "__main__":
    fig_source(); fig_ident(); fig_cert(); fig_trunc()
    print("figures in", FIG, os.listdir(FIG))
