"""
Render formula images for article1.
Output: formula_gemm.png, formula_traffic.png
Run: python render_formulas.py
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['text.usetex'] = False  # use matplotlib mathtext, no TeX install needed

FORMULAS = [
    (
        "formula_gemm.png",
        r"$C = \alpha \cdot A \times B + \beta \cdot C$",
        (5.0, 0.9),
    ),
    (
        "formula_traffic.png",
        r"$\mathrm{Data\ moved} = M \cdot N \cdot 2K \cdot 4\ \mathrm{bytes} \approx 549\ \mathrm{GB}$",
        (7.5, 0.9),
    ),
]

for filename, formula, figsize in FORMULAS:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.text(
        0.5, 0.5, formula,
        ha="center", va="center",
        fontsize=22,
        transform=ax.transAxes,
    )
    fig.patch.set_facecolor("white")
    fig.savefig(filename, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {filename}")
