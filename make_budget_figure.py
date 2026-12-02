#!/usr/bin/env python3
"""Figure and LaTeX table for the equal-pair-budget comparison (finite_budget.py records)."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = sum((json.load(open(os.path.join(R, f)))["rows"] for f in
            ("finite_budget_N8_eta1.json", "finite_budget_N8_eta0.5.json")), [])
lab = {"coarse_two": "near $\\cup$ far, 2 px", "coarse_three": "three planes, 2 px", "fine_two": "near $\\cup$ far, 6 px"}
mk = {"coarse_two": "o", "coarse_three": "s", "fine_two": "^"}
exact = {(1.0, "coarse_two"): 0.375, (1.0, "coarse_three"): 0.455, (1.0, "fine_two"): 1.434,
         (0.5, "fine_two"): 0.435}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
for ax, eta in zip(axs, (1.0, 0.5)):
    for i, cfg in enumerate(lab):
        col = f"C{i}"
        ex = sorted([r for r in rows if r["config"] == cfg and r["eta"] == eta and r["record"] == "expected"], key=lambda r: r["pairs"])
        n = [r["pairs"] for r in ex]; lb = [max(r["N_lower"], 0) for r in ex]
        ax.plot(n, lb, mk[cfg] + "-", color=col, label=lab[cfg])
        sm = [r for r in rows if r["config"] == cfg and r["eta"] == eta and r["record"].startswith("sample")]
        if sm: ax.plot([r["pairs"] for r in sm], [max(r["N_lower"], 0) for r in sm], "x", color=col, ms=5)
        if (eta, cfg) in exact: ax.axhline(exact[(eta, cfg)], color=col, ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("total detected pairs $n$")
    ax.set_title(f"$\\eta={eta:g}$"); ax.grid(alpha=0.3)
axs[0].set_ylabel("lower bound on $\\mathcal{N}$ (99\\% confidence)".replace("\\%", "%"))
axs[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "../Figures"
fig.savefig(os.path.join(out, "fig_budget.pdf"))
print("saved")
