"""Render the slide-4 sampler formulas as LaTeX-style PNG images.

matplotlib mathtext with the Computer Modern font set (no LaTeX install needed).
Run from the repository root: python docs/presentation/make_formulas.py
Writes docs/presentation/formulas/*.png. The slide shows them at 0.36x.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
OUT = Path("docs/presentation/formulas")
OUT.mkdir(parents=True, exist_ok=True)
FORMULAS = {
    "f_uniform": r"$P(i)=\dfrac{1}{N}$",
    "f_per": r"$P(i)=\dfrac{u_i}{\sum_j u_j}$",
    "f_per_u": r"$u_i=\left(|\delta_i|+10^{-6}\right)^{0.6}$",
    "f_mix": r"$P(i)=\dfrac{0.5}{N}+0.5\,P_{\mathrm{PER}}(i)$",
    "f_grouped": r"$P(i)=\dfrac{|G_{c_i}|}{N}\cdot\dfrac{u_i}{\sum_{j\in G_{c_i}}u_j}$",
}
for name, tex in FORMULAS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=20, color="#14213D")
    fig.savefig(OUT / f"{name}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
print("written to", OUT)
