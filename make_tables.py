import json, os, glob
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d = json.load(open(os.path.join(R, "identifiability_N8.json")))
c = json.load(open(os.path.join(R, "certification_N8.json")))

def st(r):
    return "$^\\dagger$" if "inaccur" in r["status"] else ""

# ---- identifiability table: two-column layout (fits the text width)
fams = ["near", "near+far", "near+int+far"]
nm = {"near": "one plane", "near+far": "near $\\cup$ far", "near+int+far": "three planes"}
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Identifiability of pixelated coincidence families on the $N=8$ space ($d^2=4096$ real parameters): rank $r_{\mathcal F}$ of the measurement map and conditioning $\kappa_{\mathcal F}$ of its identifiable subspace, for half-aperture $a/w$ and realized pitch $\Delta/w$. The three single planes have identical rank and conditioning at a given geometry and are listed once. The reference mode-resolved family has rank $4096$. Exact model quantities; $\kappa$ is an unweighted algebraic condition number, not a noise-performance prediction.}",
     r"\label{tab:ident}", r"\small", r"\begin{tabular}{@{}ccrrrr@{}}", r"\toprule",
     r"$a/w$ & $\Delta/w$ & family & $r_{\mathcal F}$ & $r_{\mathcal F}/d^2$ & $\kappa_{\mathcal F}$\\", r"\midrule"]
for ap in (1.5, 2.5, 4.0):
    for pitch in (0.125, 0.5, 1.0, 1.5):
        for f in fams:
            rr = [r for r in d["grid"] if r["aperture"] == ap and r["pitch"] == pitch and r["family"] == f]
            if not rr: continue
            r = rr[0]; real = 2*ap/r["pixels"]
            L.append(f"{ap} & {real:.3g} & {nm[f]} & {r['rank']} & {r['rank']/4096:.3f} & {r['cond']:.2g}\\\\")
        L.append(r"\addlinespace[1pt]")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("/tmp/ident_table.tex", "w").write("\n".join(L))

# ---- certification table
rows = c["rows"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Certified negativity $\mathcal N_{\rm cert}$ (dual objective) from exact two-plane (near $\cup$ far) and three-plane records on the $N=8$ space, with the true negativity $\mathcal N$ of the prepared state and the pixel-centre EPR product of the pure source (separable bound $1/4$; heuristic, see text). Primal--dual gaps are below $2\times10^{-5}$ and equality residuals below $10^{-9}$ for every entry; $^\dagger$ marks solver status ``optimal, inaccurate'' at tolerance $10^{-5}$. Pitches are realized values. Exact model predictions conditional on the $N=8$ support.}",
     r"\label{tab:cert}", r"\small", r"\begin{tabular}{@{}ccrccccc@{}}", r"\toprule",
     r"$a/w$ & $\Delta/w$ & pixels & EPR product & $\eta$ & $\mathcal N$ & $\mathcal N_{\rm cert}$ (2 planes) & $\mathcal N_{\rm cert}$ (3 planes)\\", r"\midrule"]
geoms = sorted(set((r["aperture"], r["pixels"]) for r in rows), key=lambda g: (g[0], -g[1]))
maxgap = 0; maxres = 0
for ap, npx in geoms:
    for eta in (1.0, 0.5, 0.0):
        r2 = [r for r in rows if r["aperture"] == ap and r["pixels"] == npx and r["family"] == "near+far" and abs(r["eta"]-eta) < 1e-9]
        r3 = [r for r in rows if r["aperture"] == ap and r["pixels"] == npx and r["family"] == "near+int+far" and abs(r["eta"]-eta) < 1e-9]
        if not r2: continue
        r = r2[0]; maxgap = max(maxgap, abs(r["gap"])); maxres = max(maxres, r["eq_residual"])
        s2 = f"{r['N_cert']:.3f}{st(r)}"
        if r3:
            maxgap = max(maxgap, abs(r3[0]["gap"])); maxres = max(maxres, r3[0]["eq_residual"])
            s3 = f"{r3[0]['N_cert']:.3f}{st(r3[0])}"
        else: s3 = "--"
        L.append(f"{ap} & {r['pitch']:.3g} & {npx} & {r['epr_product_pure']:.3f} & {eta} & {r['N_true']:.3f} & {s2} & {s3}\\\\")
    L.append(r"\addlinespace[1pt]")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("/tmp/cert_table.tex", "w").write("\n".join(L))
print("max gap", maxgap, "max residual", maxres)

# ---- fixed record + truncation
fx = json.load(open(os.path.join(R, "fixed_record_N8.json")))
tr = {}
for f in sorted(glob.glob(os.path.join(R, "certification_N*_trunc.json"))):
    t = json.load(open(f)); tr[t["N"]] = t
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Dependence of the certificate on the declared support (half-aperture $2$, realized pitch $0.5$). Left block: source and record both truncated to $N$ modes. Right block: the record of the $N=8$ source held fixed and the admissible state space enlarged to $N$ modes. Dual objectives; $^\dagger$ marks status ``optimal, inaccurate''.}",
     r"\label{tab:support}", r"\small", r"\begin{tabular}{@{}c ccc c cc@{}}", r"\toprule",
     r"& \multicolumn{3}{c}{source and record at $N$} & & \multicolumn{2}{c}{fixed $N=8$ record, space of $N$ modes}\\",
     r"\cmidrule{2-4}\cmidrule{6-7}",
     r"$N$ & $\mathcal N$ & $\mathcal N_{\rm cert}$, one plane & $\mathcal N_{\rm cert}$, two planes & & $\mathcal N_{\rm cert}$, two planes & gap\\", r"\midrule"]
for N in sorted(set(list(tr.keys()) + [r["N_space"] for r in fx["rows"]])):
    a = b = tv = "--"
    if N in tr:
        rn = [r for r in tr[N]["rows"] if r["family"] == "near"]; rt = [r for r in tr[N]["rows"] if r["family"] == "near+far"]
        tv = f"{rt[0]['N_true']:.3f}"; a = f"{rn[0]['N_cert']:.3f}{st(rn[0])}"; b = f"{rt[0]['N_cert']:.3f}{st(rt[0])}"
    fr = [r for r in fx["rows"] if r["N_space"] == N and r["family"] == "near+far"]
    f1 = f"{fr[0]['N_cert']:.4f}{st(fr[0])}" if fr else "--"; g1 = f"{fr[0]['gap']:.1e}" if fr else "--"
    L.append(f"{N} & {tv} & {a} & {b} & & {f1} & {g1}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("/tmp/support_table.tex", "w").write("\n".join(L))
print(open("/tmp/support_table.tex").read())
