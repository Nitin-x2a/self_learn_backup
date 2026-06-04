#!/usr/bin/env python3
"""
naive_gif.py — Naive GEMM: every thread loads its own values from VRAM.

Layers (top → bottom):
  Matrices  — A (2×4) | B (4×2) | C (2×2)  [logical representation]
  VRAM      — flat A (8) | flat B (8) | flat C (4)  [memory layout]
  Threads   — T0 T1 T2 T3

Animation per thread:
  load  — VRAM + matrix slots for this thread glow amber/blue
  acc   — thread box shows computed value
  writeback — all thread boxes green, VRAM-C goes green
"""
import io, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# ── Data ──────────────────────────────────────────────────────────────────────
A = np.array([[1,2,3,4],[5,6,7,8]], dtype=int)
B = np.array([[1,5],[2,6],[3,7],[4,8]], dtype=int)
C = A @ B
M, K = A.shape
_, N = B.shape

vram_a = A.flatten()
vram_b = B.flatten(order='F')   # col-major: [1,2,3,4,5,6,7,8]
vram_c = C.flatten()

def thread_a_slots(t):
    r = t // N
    return list(range(r*K, r*K+K))

def thread_b_slots(t):
    c = t % N
    return list(range(c*K, c*K+K))

N_THR = M * N

# ── Style ─────────────────────────────────────────────────────────────────────
CELL   = 0.78
VCW    = 0.66
VCH    = 0.58
GAP_H  = 0.72
GAP_V  = 2.60
GAP_V_MAT = 3.10   # extra gap between Logical layout and VRAM
FONT   = 14
LFONT  = 17
VFONT  = 13
SFONT  = 12

IDLE_C  = "#E8E8E8"
GRID_C  = "#C0C0C0"
AMB_HI  = "#FF8C00"
AMB_LO  = "#FFE0B2"
BLU_HI  = "#1E90FF"
BLU_LO  = "#BBDEFB"
THR_IDLE= "#E0E0E0"
THR_ACT = "#FF8C00"
THR_DONE= "#4CAF73"
GRN_HI  = "#4CAF73"
GRN_LO  = "#C8E6C9"
BOX_PAD = 0.40   # layer box padding

# Layer box colours
LBOX_MAT_EC  = "#AAAAAA"
LBOX_VRAM_EC = "#888888"
LBOX_THR_EC  = "#888888"
LBOX_BG      = "#FAFAFA"
GPU_EC       = "#43A047"   # green dashed — GPU chip boundary

# ── Layout ────────────────────────────────────────────────────────────────────
THR_W  = CELL
THR_H  = VCH
THR_SP = 0.34

THR_Y  = BOX_PAD + 0.30

VRAM_Y = THR_Y + THR_H + GAP_V
VA_W   = len(vram_a)*(VCW+0.06) - 0.06
VB_W   = len(vram_b)*(VCW+0.06) - 0.06
VC_W   = len(vram_c)*(VCW+0.06) - 0.06
VRAM_W = VA_W + GAP_H + VB_W + GAP_H + VC_W

MAT_Y  = VRAM_Y + VCH + GAP_V_MAT
MA_W   = K*CELL
MB_W   = N*CELL
MC_W   = N*CELL
MAT_W  = MA_W + GAP_H + MB_W + GAP_H + MC_W

FW = max(VRAM_W, MAT_W, N_THR*(THR_W+THR_SP)-THR_SP) + 2*BOX_PAD + 0.40

def cx(w): return (FW - w) / 2

Ax0  = cx(MAT_W)
Bx0  = Ax0 + MA_W + GAP_H
Cx0  = Bx0 + MB_W + GAP_H

VAx0 = cx(VRAM_W)
VBx0 = VAx0 + VA_W + GAP_H
VCx0 = VBx0 + VB_W + GAP_H

Tx   = [cx(N_THR*(THR_W+THR_SP)-THR_SP) + t*(THR_W+THR_SP) for t in range(N_THR)]

MAT_H     = max(M,K)*CELL
MATLBL_Y  = MAT_Y + MAT_H + 0.12
VRAMLBL_Y = VRAM_Y + VCH + 0.20
THRLBL_Y  = THR_Y + THR_H + 0.20

GPU_Y_BOT = THR_Y   - BOX_PAD * 1.1
GPU_Y_TOP = THR_Y   + THR_H + BOX_PAD          # flush to top of content + padding
GPU_PAD   = BOX_PAD * 1.4

Y_TOP = MATLBL_Y + 1.00
Y_BOT = -0.50

OUTPUT = pathlib.Path(__file__).parent / "naive.gif"


# ── Helpers ───────────────────────────────────────────────────────────────────
def dcell(ax, x, y, w, h, color, val=None, fs=FONT, bold=False,
          ec=GRID_C, lw=0.9, zo=2):
    ax.add_patch(patches.Rectangle(
        (x, y), w, h, linewidth=lw, edgecolor=ec, facecolor=color, zorder=zo))
    if val is not None:
        ax.text(x+w/2, y+h/2, str(val), ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal",
                color="#1a1a1a", zorder=zo+1)

def lbl(ax, x, y, txt, fs=LFONT, color="#444", bold=True, va="bottom", ha="center"):
    ax.text(x, y, txt, ha=ha, va=va, fontsize=fs,
            fontweight="bold" if bold else "normal", color=color)

def layer_box(ax, x0, y0, w, h, ec, label_txt, label_y, lfs=LFONT-1, lc="#555", bold=True):
    pad = BOX_PAD
    ax.add_patch(patches.FancyBboxPatch(
        (x0-pad, y0-pad*1.3), w+2*pad, h+pad*2.3,
        boxstyle="round,pad=0.06", linewidth=1.6,
        edgecolor=ec, facecolor=LBOX_BG, zorder=0))
    lbl(ax, x0+w/2, label_y, label_txt, fs=lfs, color=lc, bold=bold)

def gpu_boundary(ax, x0, y_bot, x1, y_top):
    """Dashed green box marking the GPU on-chip region."""
    gpad = GPU_PAD
    rect = patches.FancyBboxPatch(
        (x0-gpad, y_bot-gpad*0.6), (x1-x0)+2*gpad, (y_top-y_bot)+gpad*1.2,
        boxstyle="round,pad=0.08", linewidth=2.2,
        edgecolor=GPU_EC, facecolor="#F1F8F1", linestyle="dashed", zorder=0)
    ax.add_patch(rect)
    box_top = y_top + gpad * 0.6
    lbl(ax, (x0+x1)/2, box_top + 0.20, "GPU  (on-chip)",
        fs=SFONT+1, color=GPU_EC, bold=True)


# ── Render ────────────────────────────────────────────────────────────────────
def render(active_t, phase, done):
    fig, ax = plt.subplots(figsize=(FW*0.95, (Y_TOP-Y_BOT)*0.95), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, FW); ax.set_ylim(Y_BOT, Y_TOP)
    ax.set_aspect("equal"); ax.axis("off")

    a_sl = thread_a_slots(active_t) if active_t is not None else []
    b_sl = thread_b_slots(active_t) if active_t is not None else []

    # ── Layer boxes (drawn first, behind everything) ───────────────────────────
    layer_box(ax, Ax0, MAT_Y, MAT_W, MAT_H,
              LBOX_MAT_EC, "Logical layout", MAT_Y+MAT_H+BOX_PAD+0.14, lfs=SFONT+2, lc="#888")
    layer_box(ax, VAx0, VRAM_Y, VRAM_W, VCH,
              LBOX_VRAM_EC, "VRAM",
              VRAM_Y+VCH+BOX_PAD+0.12, lfs=SFONT+2, lc="#555")
    # GPU chip boundary (dashed green) around Threads
    thr_x0 = Tx[0]
    thr_x1 = Tx[-1] + THR_W
    gpu_boundary(ax, thr_x0, GPU_Y_BOT, thr_x1, GPU_Y_TOP)

    # ── Matrix A ──────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(K):
            flat = r*K + c
            if phase == 'load' and flat in a_sl:
                col = AMB_HI
            elif (active_t is not None and r == active_t//N and phase == 'acc') or \
                 any(r == t//N for t in done):
                col = AMB_LO
            else:
                col = IDLE_C
            dcell(ax, Ax0+c*CELL, MAT_Y+(M-1-r)*CELL, CELL, CELL, col, A[r,c])

    # ── Matrix B ──────────────────────────────────────────────────────────────
    for r in range(K):
        for c in range(N):
            flat_cm = c*K + r
            if phase == 'load' and flat_cm in b_sl:
                col = BLU_HI
            elif (active_t is not None and c == active_t%N and phase == 'acc') or \
                 any(c == t%N for t in done):
                col = BLU_LO
            else:
                col = IDLE_C
            dcell(ax, Bx0+c*CELL, MAT_Y+(K-1-r)*CELL, CELL, CELL, col, B[r,c])

    # ── Matrix C ──────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(N):
            t = r*N + c
            if phase == 'writeback' or t in done:
                col, val, bd = GRN_LO, C[r,c], True
            else:
                col, val, bd = IDLE_C, f"C{t+1}", False
            dcell(ax, Cx0+c*CELL, MAT_Y+(M-1-r)*CELL, CELL, CELL, col, val, bold=bd)

    lbl(ax, Ax0+MA_W/2, MAT_Y - BOX_PAD*0.55, "A", va="top")
    lbl(ax, Bx0+MB_W/2, MAT_Y - BOX_PAD*0.55, "B", va="top")
    lbl(ax, Cx0+MC_W/2, MAT_Y - BOX_PAD*0.55, "C", va="top")

    # ── VRAM-A ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_a):
        x = VAx0 + i*(VCW+0.06)
        if phase == 'load' and i in a_sl:
            col = AMB_HI
        elif (i in a_sl and phase == 'acc') or any(i in thread_a_slots(t) for t in done):
            col = AMB_LO
        else:
            col = IDLE_C
        dcell(ax, x, VRAM_Y, VCW, VCH, col, v, fs=VFONT)

    # ── VRAM-B ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_b):
        x = VBx0 + i*(VCW+0.06)
        if phase == 'load' and i in b_sl:
            col = BLU_HI
        elif (i in b_sl and phase == 'acc') or any(i in thread_b_slots(t) for t in done):
            col = BLU_LO
        else:
            col = IDLE_C
        dcell(ax, x, VRAM_Y, VCW, VCH, col, v, fs=VFONT)

    # ── VRAM-C ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_c):
        x = VCx0 + i*(VCW+0.06)
        if phase == 'writeback':
            col, val, bd = GRN_HI, v, True
        elif i in done:
            col, val, bd = GRN_LO, v, False
        else:
            col, val, bd = IDLE_C, f"C{i+1}", False
        dcell(ax, x, VRAM_Y, VCW, VCH, col, val, fs=VFONT, bold=bd)

    # VRAM group sub-labels
    lbl(ax, VAx0+VA_W/2, VRAM_Y-BOX_PAD*0.8, "A  (row-major)", fs=SFONT+1, color="#555", bold=True)
    lbl(ax, VBx0+VB_W/2, VRAM_Y-BOX_PAD*0.8, "B  (col-major)", fs=SFONT+1, color="#555", bold=True)
    lbl(ax, VCx0+VC_W/2, VRAM_Y-BOX_PAD*0.8, "C  (row-major)", fs=SFONT+1, color="#555", bold=True)

    # ── Threads ───────────────────────────────────────────────────────────────
    for t in range(N_THR):
        x = Tx[t]
        if t in done:
            col, val = THR_DONE, str(vram_c[t])
        elif t == active_t and phase in ('load','acc'):
            col  = THR_ACT
            val  = "..." if phase == 'load' else str(int(vram_c[t]))
        else:
            col, val = THR_IDLE, None
        dcell(ax, x, THR_Y, THR_W, THR_H, col, val, fs=VFONT+1, bold=True)
        lbl(ax, x+THR_W/2, THR_Y-0.07, f"T{t}", fs=SFONT+1, color="#555",
            bold=False, va="top")

    lbl(ax, FW/2, THRLBL_Y, "Threads", fs=LFONT-1, color="#555", bold=True)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white",
                edgecolor="none", bbox_inches=None)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Frames ────────────────────────────────────────────────────────────────────
frames, durations = [], []
def add(img, ms): frames.append(img); durations.append(ms)

done = set()
add(render(None, 'idle', done), 2000)

for t in range(N_THR):
    add(render(t, 'load', done), 1200)
    add(render(t, 'load', done), 500)
    add(render(t, 'acc',  done), 900)
    done.add(t)

add(render(None, 'writeback', done), 1200)
add(render(None, 'writeback', done), 1000)
add(render(None, 'writeback', done), 3800)

frames[0].save(OUTPUT, save_all=True, append_images=frames[1:],
               duration=durations, loop=0, optimize=False)
total_s = sum(durations)/1000
print(f"✅  {OUTPUT}  —  {len(frames)} frames, {total_s:.1f}s per loop")

