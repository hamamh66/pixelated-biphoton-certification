"""Regenerate the certification and support tables in Results.tex from
the validated results (N_cert_valid), keeping the longtable scaffolding."""
import json, os, glob, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RES = sys.argv[1]
s = open(RES).read()
c = json.load(open(os.path.join(R, "certification_N8.json")))
rows = c["rows"]
def st(r): return "$^\\dagger$" if "inaccur" in r["status"] else ""
L = []
geoms = sorted(set((r["aperture"], r["pixels"]) for r in rows), key=lambda g: (g[0], -g[1]))
maxdiff = 0
for ap, npx in geoms:
    for eta in (1.0, 0.5, 0.0):
        r2 = [r for r in rows if r["aperture"] == ap and r["pixels"] == npx and r["family"] == "near+far" and abs(r["eta"]-eta) < 1e-9]
        r3 = [r for r in rows if r["aperture"] == ap and r["pixels"] == npx and r["family"] == "near+int+far" and abs(r["eta"]-eta) < 1e-9]
        if not r2: continue
        r = r2[0]; v2 = max(r["N_cert_valid"], 0.0); maxdiff = max(maxdiff, abs(r["N_cert_valid"] - r["N_primal"]))
        s2 = f"{v2:.3f}{st(r)}"
        if r3:
            v3 = max(r3[0]["N_cert_valid"], 0.0); maxdiff = max(maxdiff, abs(r3[0]["N_cert_valid"] - r3[0]["N_primal"])); s3 = f"{v3:.3f}{st(r3[0])}"
        else: s3 = "--"
        L.append(f"{ap} & {r['pitch']:.3g} & {npx} & {r['epr_product_pure']:.3f} & {eta} & {r['N_true']:.3f} & {s2} & {s3}\\\\")
    L.append(r"\addlinespace[1pt]")
body = "\n".join(L)
# replace body of tab:cert longtable: between the second \endhead and \bottomrule
m = re.search(r"(\\label\{tab:cert\}.*?\\endlastfoot\n)(.*?)(\\end\{longtable\})", s, re.S)
assert m, "cert table not found"
s = s[:m.start(2)] + body + "\n" + s[m.end(2):]
print("max |valid - primal| over certification sweep:", maxdiff)

# support table
fx = json.load(open(os.path.join(R, "fixed_record_N8.json")))
tr = {}
for f in sorted(glob.glob(os.path.join(R, "certification_N*_trunc.json"))):
    t = json.load(open(f)); tr[t["N"]] = t
L = []
for N in sorted(set(list(tr.keys()) + [r["N_space"] for r in fx["rows"]])):
    tv = a = ap_ = b = "--"
    if N in tr:
        rn = [r for r in tr[N]["rows"] if r["family"] == "near"]; rt = [r for r in tr[N]["rows"] if r["family"] == "near+far"]
        tv = f"{rt[0]['N_true']:.3f}"; a = f"{max(rn[0]['N_cert_valid'],0):.3f}"; ap_ = f"{rn[0]['N_primal']:.3f}{st(rn[0])}"; b = f"{max(rt[0]['N_cert_valid'],0):.3f}"
    fr = [r for r in fx["rows"] if r["N_space"] == N and r["family"] == "near+far"]
    f1 = f"{max(fr[0]['N_cert_valid'],0):.4f}" if fr else "--"; f2 = f"{fr[0]['N_primal']:.4f}" if fr else "--"
    L.append(f"{N} & {tv} & {a} & {ap_} & {b} & & {f1} & {f2}\\\\")
new_support = r"""\begin{table}[t]
\centering
\caption{Dependence of the certificate on the declared support (half-aperture $2$, realized pitch $0.5$). Left block: source and record both truncated to $N$ modes; for the single plane both the validated dual bound and the primal objective are given, because they differ (see text). Right block: the record of the $N=8$ source held fixed and the admissible state space enlarged to $N$ modes. $^\dagger$ marks primal status ``optimal, inaccurate''.}
\label{tab:support}
\small
\begin{tabular}{@{}c cccc c cc@{}}
\toprule
& \multicolumn{4}{c}{source and record at $N$} & & \multicolumn{2}{c}{fixed $N=8$ record, space of $N$ modes}\\
\cmidrule{2-5}\cmidrule{7-8}
$N$ & $\mathcal N$ & one plane, dual & one plane, primal & two planes & & two planes, dual & two planes, primal\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}"""
m = re.search(r"\\begin\{table\}\[t\]\n\\centering\n\\caption\{Dependence of the certificate.*?\\end\{table\}", s, re.S)
assert m, "support table not found"
s = s[:m.start()] + new_support + s[m.end():]
open(RES, "w").write(s)
print("tables updated")
for N in sorted(tr):
    rn = [r for r in tr[N]["rows"] if r["family"] == "near"][0]; rt = [r for r in tr[N]["rows"] if r["family"] == "near+far"][0]
    print(N, "near: valid", rn["N_cert_valid"], "primal", rn["N_primal"], "mineig", rn["min_eig_primal"], "| two: valid", rt["N_cert_valid"], "primal", rt["N_primal"], "true", rt["N_true"])
for r in fx["rows"]: print("fixed", r["N_space"], r["N_cert_valid"], r["N_primal"], r["status"])
