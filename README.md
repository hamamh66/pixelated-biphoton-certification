# Pixelated biphoton entanglement certification

Code and numerical records for the article *Spatial entanglement certification with pixelated biphoton detection: Effects of plane, pitch, and mode support* (S. Guizani, I. Alreshidi, H. Hamam).

The code models a double-Gaussian spatial biphoton in a truncated Hermite–Gauss basis, builds pixelated coincidence POVMs in the near field, far field and an intermediate plane (including outside-aperture outcomes), and computes:

- rank and conditioning of the measurement map (identifiability);
- validated dual lower bounds on the negativity of all states compatible with an exact record (semidefinite programming with spectral repair of the dual point);
- the dependence of the bound on the declared mode support, for a fixed record and enlarged admissible spaces;
- lower bounds at 99 % confidence for an equal budget of detected pairs, with Hoeffding confidence boxes and a union bound over outcomes.

All probabilities are exact model predictions; no experimental data are used.

## Requirements
Python 3 with NumPy, SciPy, CVXPY (SCS solver) and Matplotlib; ReportLab for the framework figure.

## Reproduction
```
python3 biphoton_certification.py ident 8
python3 biphoton_certification.py cert 8
python3 biphoton_certification.py trunc
python3 biphoton_certification.py fixed
python3 fixed12_dual.py
python3 finite_budget.py 1.0
python3 finite_budget.py 0.5
python3 make_figures.py Figures
python3 make_budget_figure.py Figures
python3 make_framework.py Figures
```
`update_tables.py` exports the validated bounds into LaTeX table bodies; `make_tables.py` is a legacy export based on unvalidated solver duals and is kept for reference only.

## Contents
- `results/` — JSON records of every reported number (identifiability, exact-record certification, support tests, finite-budget comparison).
- `Figures/` — figures generated from these records.

## License
Creative Commons Attribution 4.0 International (CC BY 4.0).
