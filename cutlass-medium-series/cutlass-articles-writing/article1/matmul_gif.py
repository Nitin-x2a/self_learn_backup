#!/usr/bin/env python3
"""
matmul_gif.py — Animated GEMM visualization for the Medium article.

Per output element C[i,j]:
  1. Highlight row i of A, col j of B in the main matrices
  2. Extract them into a computation strip below (col B rotated as row)
  3. Flash each element pair k=0..K-1 with the running product
  4. Show the sum and a curved arrow into C[i,j]
  5. Fill C[i,j] green

Output : matmul.gif
Requires: pip install numpy matplotlib pillow
"""

import io, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# ── Matrices ─────────────────────────────────────────────────────────────────
A = np.array([[2, 1, 0],
              [0, 2, 1],
              [1, 0, 2]], dtype=int)

B = np.array([[1, 0, 1],
              [1, 1, 0],
              [0, 1, 1]], dtype=int)

# C = [[3,1,2],[2,3,1],[1,2,3]] — values stay small, easy to verify mentally

C = A @ B
M, K = A.shape
_, N = B.shape

# ── Style ─────────────────────────────────────────────────────────────────────
CELL   = 0.85
GAP    = 1.10
FONT   = 13     # matrix cell font
LFONT  = 15     # matrix label font
OFONT  = 18     # operator font (×, =)
ZFONT  = 12     # computation zone font

ROW_C    = "#FFB347"   # amber        — highlighted row in A
COL_C    = "#7EC8E3"   # steel blue   — highlighted col in B
ACT_A    = "#FF8C00"   # dark amber   — current k element in A
ACT_B    = "#1E90FF"   # dark blue    — current k element in B
RES_C    = "#4CAF73"   # green        — result in C
DONE_C   = "#C8E6C9"   # pale green   — already-computed C cells
IDLE_C   = "#F4F4F4"   # light gray   — idle cells
GRID_C   = "#BBBBBB"   # grid lines
PROD_C   = "#DFF0D8"   # light green  — product cells
ACT_P    = "#52C66F"   # bright green — current product (being computed)
TARGET_C = "#FFFACD"   # lemon        — C target cell during sum step

# ── Layout ────────────────────────────────────────────────────────────────────
# Computation zone sits below the main matrices.
# Three cell-rows (bottom to top): products, B-col rotated, A-row.
CZ_ROWH  = CELL + 0.30     # row height including inter-row gap = 1.15
PROD_Y   = 0.20             # bottom of products row
COL_Y    = PROD_Y + CZ_ROWH   # = 1.35  (B col rotated)
ROW_Y    = COL_Y  + CZ_ROWH   # = 2.50  (A row)
HEADER_Y = ROW_Y + CELL + 0.10  # header text top = 3.45
CZ_GAP   = 0.80             # gap between header and matrix bottom
MAT_Y0   = HEADER_Y + 0.22 + CZ_GAP   # bottom of matrix cell rows = 4.47

Ax0 = 0.0
Bx0 = Ax0 + K * CELL + GAP           # = 3.65
Cx0 = Bx0 + N * CELL + GAP           # = 7.30
FW  = Cx0 + N * CELL + 0.35          # = 10.20

MAT_LABEL_Y = MAT_Y0 + M * CELL + 0.22   # = 7.24
Y_TOP       = MAT_LABEL_Y + 0.40          # = 7.64
Y_BOT       = 0.0

CZ_X0 = (FW - K * CELL) / 2    # K cells centered horizontally = 3.825

OUTPUT = pathlib.Path(__file__).parent / "matmul.gif"


# ── Drawing helpers ───────────────────────────────────────────────────────────
def dcell(ax, x, y, color, val=None, bold=False, fs=FONT, lw=0.7, ec=GRID_C):
    ax.add_patch(patches.Rectangle(
        (x, y), CELL, CELL, linewidth=lw, edgecolor=ec, facecolor=color, zorder=2))
    if val is not None:
        ax.text(x + CELL/2, y + CELL/2, str(val),
                ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal",
                color="#1a1a1a", zorder=3)


# ── Render one frame ──────────────────────────────────────────────────────────
def render(filled, hi_i, hi_j, step=None):
    """
    step: None
        | ('highlight',)    — matrices highlighted; no computation zone
        | ('extract',)      — comp zone shown, row/col visible, no products
        | ('multiply', k)   — k-th pair flashing; products 0..k-1 shown
        | ('sum',)          — all products + sum text + arrow; C cell lemon
        | ('done',)         — C[hi_i,hi_j] filled green
    """
    scale = 0.85
    fig, ax = plt.subplots(
        figsize=((FW + 0.30) * scale, (Y_TOP + 0.30) * scale), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(-0.12, FW + 0.12)
    ax.set_ylim(Y_BOT - 0.12, Y_TOP + 0.12)
    ax.set_aspect("equal")
    ax.axis("off")

    st = step[0] if step else None

    # ── A ────────────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(K):
            if r == hi_i:
                col = ACT_A if (st == 'multiply' and c == step[1]) else ROW_C
            else:
                col = IDLE_C
            dcell(ax, Ax0 + c*CELL, MAT_Y0 + (M-1-r)*CELL, col, A[r, c])

    # ── B ────────────────────────────────────────────────────────────────────
    for r in range(K):
        for c in range(N):
            if c == hi_j:
                col = ACT_B if (st == 'multiply' and r == step[1]) else COL_C
            else:
                col = IDLE_C
            dcell(ax, Bx0 + c*CELL, MAT_Y0 + (K-1-r)*CELL, col, B[r, c])

    # ── C ────────────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(N):
            is_tgt = (r == hi_i and c == hi_j)
            if is_tgt and st == 'done':
                dcell(ax, Cx0 + c*CELL, MAT_Y0 + (M-1-r)*CELL,
                      RES_C, C[r, c], bold=True)
            elif is_tgt and st == 'sum':
                dcell(ax, Cx0 + c*CELL, MAT_Y0 + (M-1-r)*CELL, TARGET_C)
            elif (r, c) in filled:
                dcell(ax, Cx0 + c*CELL, MAT_Y0 + (M-1-r)*CELL,
                      DONE_C, C[r, c])
            else:
                dcell(ax, Cx0 + c*CELL, MAT_Y0 + (M-1-r)*CELL, IDLE_C)

    # ── Labels & operators ───────────────────────────────────────────────────
    for lbl, x in [("A", Ax0 + K*CELL/2), ("B", Bx0 + N*CELL/2),
                   ("C", Cx0 + N*CELL/2)]:
        ax.text(x, MAT_LABEL_Y, lbl, ha="center", va="bottom",
                fontsize=LFONT, fontweight="bold", color="#333")

    op_y = MAT_Y0 + M * CELL / 2
    ax.text(Ax0 + K*CELL + GAP/2, op_y, "×",
            ha="center", va="center", fontsize=OFONT, color="#666")
    ax.text(Bx0 + N*CELL + GAP/2, op_y, "=",
            ha="center", va="center", fontsize=OFONT, color="#666")

    # ── Computation zone ─────────────────────────────────────────────────────
    if step and hi_i is not None and st != 'highlight':
        _draw_comp(ax, hi_i, hi_j, step)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white",
                edgecolor="none", bbox_inches=None)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Computation zone renderer ─────────────────────────────────────────────────
def _draw_comp(ax, i, j, step):
    st       = step[0]
    k_active = step[1] if len(step) > 1 else None

    # Header — removed

    # ── A row (top strip) ──
    for k in range(K):
        c = ACT_A if (st == 'multiply' and k == k_active) else ROW_C
        dcell(ax, CZ_X0 + k*CELL, ROW_Y, c, A[i, k], fs=ZFONT)

    # × symbols between A-row and B-col
    sym_y1 = (ROW_Y + COL_Y + CELL) / 2
    for k in range(K):
        ax.text(CZ_X0 + k*CELL + CELL/2, sym_y1, "×",
                ha="center", va="center", fontsize=10, color="#bbb")

    # ── B col rotated as row (mid strip) ──
    for k in range(K):
        c = ACT_B if (st == 'multiply' and k == k_active) else COL_C
        dcell(ax, CZ_X0 + k*CELL, COL_Y, c, B[k, j], fs=ZFONT)

    # = symbols between B-col and products
    sym_y2 = (COL_Y + PROD_Y + CELL) / 2
    for k in range(K):
        ax.text(CZ_X0 + k*CELL + CELL/2, sym_y2, "=",
                ha="center", va="center", fontsize=10, color="#bbb")

    # ── Products row (bottom strip) ──
    if st == 'extract':
        k_done = []
    elif st == 'multiply':
        k_done = list(range(k_active))
    else:   # sum / done
        k_done = list(range(K))

    for k in range(K):
        val = A[i, k] * B[k, j]
        if k in k_done:
            dcell(ax, CZ_X0 + k*CELL, PROD_Y, PROD_C, val, fs=ZFONT)
        elif st == 'multiply' and k == k_active:
            dcell(ax, CZ_X0 + k*CELL, PROD_Y, ACT_P, val,
                  bold=True, fs=ZFONT, lw=1.5, ec="#2a8a4a")
        else:
            dcell(ax, CZ_X0 + k*CELL, PROD_Y, "#E8E8E8", fs=ZFONT)

    # ── Sum text + curved arrow into C (sum and done steps) ──
    SUM_X = CZ_X0 + K * CELL + 0.22

    if st in ('sum', 'done'):
        total = int(C[i, j])
        ax.text(SUM_X, PROD_Y + CELL/2, f"= {total}",
                ha="left", va="center",
                fontsize=15, fontweight="bold", color=RES_C)
        # Curved arrow from sum text to C[i,j]
        ax.annotate("",
            xy=(Cx0 + j*CELL + CELL/2, MAT_Y0 + (M-1-i)*CELL),
            xytext=(SUM_X + 0.55, PROD_Y + CELL/2),
            arrowprops=dict(arrowstyle="->", color=RES_C, lw=2.0,
                            connectionstyle="arc3,rad=-0.20"),
            zorder=5)

    elif st == 'multiply' and k_active is not None:
        # Running accumulator to right of products
        partial = int(sum(A[i, k] * B[k, j] for k in range(k_active)))
        ax.text(SUM_X, PROD_Y + CELL/2, f"acc = {partial}",
                ha="left", va="center", fontsize=10.5, color="#999")


# ── Build frame list ──────────────────────────────────────────────────────────
frames, durations = [], []

def add(img, ms):
    frames.append(img)
    durations.append(ms)

# Intro: blank matrices
blank = render(set(), None, None)
add(blank, 2400)
add(blank, 1400)

# Per element: flash highlight → extract → k multiply steps → sum → fill C
filled = set()
for i in range(M):
    for j in range(N):
        add(render(filled, i, j, ('highlight',)),     700)
        add(render(filled, i, j, ('extract',)),       1400)
        for k in range(K):
            add(render(filled, i, j, ('multiply', k)), 1100)
        add(render(filled, i, j, ('sum',)),            1700)
        add(render(filled, i, j, ('done',)),          2200)
        filled.add((i, j))

# Outro: full C
full = render(filled, None, None)
add(full, 2000)
add(full, 2000)
add(full, 4400)

# ── Save GIF ──────────────────────────────────────────────────────────────────
frames[0].save(
    OUTPUT,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
    optimize=False,
)
total_s = sum(durations) / 1000
print(f"✅  {OUTPUT}  —  {len(frames)} frames, {total_s:.1f}s per loop")
