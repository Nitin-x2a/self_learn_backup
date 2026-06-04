#!/usr/bin/env python3
"""
tiled_gif.py — Tiled GEMM: load once into SMEM, reuse across threads.

Layers (top → bottom):
  Matrices — A (2×4, tile boxes) | B (4×2, tile boxes) | C (2×2)  [logical]
  VRAM     — flat A (8) | flat B (8) | flat C (4)
  SMEM     — A-tile (4 slots) | B-tile (4 slots)
  Threads  — T0 T1 T2 T3  (show acc value)

K-tile 0: A[:,0:2], B[0:2,:]  → partial acc: T0=5, T1=17, T2=17, T3=61
K-tile 1: A[:,2:4], B[2:4,:]  → final:       T0=30, T1=70, T2=70, T3=174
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
vram_b = B.flatten(order='F')
vram_c = C.flatten()

TILE_K  = 2
N_KTILES = K // TILE_K
N_SMEM_A = M * TILE_K   # 4 elements per A-tile
N_SMEM_B = N * TILE_K   # 4 elements per B-tile

def ktile_a_slots(kt):
    return [r*K + kt*TILE_K + kk for r in range(M) for kk in range(TILE_K)]

def ktile_b_slots(kt):
    return [c*K + kt*TILE_K + kk for c in range(N) for kk in range(TILE_K)]

def ktile_a_values(kt):
    return [A[r, kt*TILE_K+kk] for r in range(M) for kk in range(TILE_K)]

def ktile_b_values(kt):
    return [B[kt*TILE_K+kk, c] for c in range(N) for kk in range(TILE_K)]

def partial_acc(kt_up_to):
    acc = [0]*4
    for kt in range(kt_up_to+1):
        for t in range(M*N):
            r, c = t//N, t%N
            for kk in range(TILE_K):
                acc[t] += A[r, kt*TILE_K+kk] * B[kt*TILE_K+kk, c]
    return acc

# ── Style ─────────────────────────────────────────────────────────────────────
CELL   = 0.78
VCW    = 0.64
VCH    = 0.56
SCW    = 0.66
SCH    = 0.56
GAP_H  = 0.72
GAP_V  = 2.60
GAP_V_MAT = 3.10   # extra gap between Logical layout and VRAM
FONT   = 18
LFONT  = 22
VFONT  = 14
SFONT  = 16
BOX_PAD = 0.40

IDLE_C  = "#E8E8E8"
GRID_C  = "#C0C0C0"
AMB_HI  = "#FF8C00"
AMB_LO  = "#FFE0B2"
BLU_HI  = "#1E90FF"
BLU_LO  = "#BBDEFB"
SMEM_BG = "#EDEDFF"
SMEM_EC = "#7B7BC8"
THR_IDLE= "#E0E0E0"
THR_ACT = "#FF8C00"
THR_DONE= "#4CAF73"
GRN_HI  = "#4CAF73"
GRN_LO  = "#C8E6C9"

LBOX_MAT_EC  = "#AAAAAA"
LBOX_VRAM_EC = "#888888"
LBOX_BG      = "#FAFAFA"
GPU_EC       = "#43A047"   # green dashed — GPU chip boundary

# ── Layout ────────────────────────────────────────────────────────────────────
THR_W  = CELL
THR_H  = VCH
THR_SP = 0.34
N_THR  = M * N

THR_Y   = BOX_PAD + 0.30

SMEM_Y  = THR_Y + THR_H + GAP_V
SA_W    = N_SMEM_A * (SCW+0.06) - 0.06   # 4 cells
SB_W    = N_SMEM_B * (SCW+0.06) - 0.06   # 4 cells
SMEM_W  = SA_W + GAP_H + SB_W

VRAM_Y  = SMEM_Y + SCH + GAP_V
VA_W    = len(vram_a)*(VCW+0.06) - 0.06
VB_W    = len(vram_b)*(VCW+0.06) - 0.06
VC_W    = len(vram_c)*(VCW+0.06) - 0.06
VRAM_W  = VA_W + GAP_H + VB_W + GAP_H + VC_W

MAT_Y   = VRAM_Y + VCH + GAP_V_MAT
MA_W = K*CELL; MB_W = N*CELL; MC_W = N*CELL
MAT_W   = MA_W + GAP_H + MB_W + GAP_H + MC_W
MAT_H   = max(M,K)*CELL

FW = max(VRAM_W, MAT_W, SMEM_W, N_THR*(THR_W+THR_SP)-THR_SP) + 2*BOX_PAD + 0.40

def cx(w): return (FW-w)/2

Ax0  = cx(MAT_W);  Bx0 = Ax0+MA_W+GAP_H;  Cx0 = Bx0+MB_W+GAP_H
VAx0 = cx(VRAM_W); VBx0= VAx0+VA_W+GAP_H; VCx0= VBx0+VB_W+GAP_H
SAx0 = cx(SMEM_W); SBx0= SAx0+SA_W+GAP_H
Tx   = [cx(N_THR*(THR_W+THR_SP)-THR_SP)+t*(THR_W+THR_SP) for t in range(N_THR)]

MATLBL_Y  = MAT_Y + MAT_H + 0.12
VRAMLBL_Y = VRAM_Y + VCH + 0.20
SMEMLBL_Y = SMEM_Y + SCH + 0.20
THRLBL_Y  = THR_Y + THR_H + 0.20

# GPU chip boundary spans SMEM + Threads
GPU_Y_BOT = THR_Y  - BOX_PAD * 1.6   # extended bottom for thread label room
GPU_Y_TOP = SMEM_Y + SCH - 0.20      # lower top = more gap with VRAM; SMEM box stays inside
GPU_PAD   = BOX_PAD * 1.5

Y_TOP = MATLBL_Y + 1.00
Y_BOT = -0.85

OUTPUT = pathlib.Path(__file__).parent / "tiled.gif"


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

def layer_box(ax, x0, y0, w, h, ec, label_txt, label_y, lfs=LFONT-1, lc="#555", bold=True, vpad=None):
    pad = BOX_PAD
    vp = vpad if vpad is not None else pad
    ax.add_patch(patches.FancyBboxPatch(
        (x0-pad, y0-vp*1.3), w+2*pad, h+vp*2.3,
        boxstyle="round,pad=0.06", linewidth=1.6,
        edgecolor=ec, facecolor=LBOX_BG, zorder=0))
    lbl(ax, x0+w/2, label_y, label_txt, fs=lfs, color=lc, bold=bold)

def gpu_boundary(ax, x0, y_bot, x1, y_top):
    gpad = GPU_PAD
    ax.add_patch(patches.FancyBboxPatch(
        (x0-gpad, y_bot-gpad*0.6), (x1-x0)+2*gpad, (y_top-y_bot)+gpad*1.2,
        boxstyle="round,pad=0.08", linewidth=2.2,
        edgecolor=GPU_EC, facecolor="#F1F8F1", linestyle="dashed", zorder=0))
    box_top = y_top + gpad * 0.6
    lbl(ax, (x0+x1)/2, box_top + 0.20, "GPU  (on-chip)",
        fs=SFONT+1, color=GPU_EC, bold=True)


# ── Render ────────────────────────────────────────────────────────────────────
def render(kt, phase, acc_vals):
    fig, ax = plt.subplots(figsize=(FW*0.95, (Y_TOP-Y_BOT)*0.95), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, FW); ax.set_ylim(Y_BOT, Y_TOP)
    ax.set_aspect("equal"); ax.axis("off")

    a_sl  = ktile_a_slots(kt)
    b_sl  = ktile_b_slots(kt)
    a_val = ktile_a_values(kt)
    b_val = ktile_b_values(kt)
    prev_a = ktile_a_slots(0) if kt==1 else []
    prev_b = ktile_b_slots(0) if kt==1 else []
    smem_loaded = phase in ('smem_load','thr_acc')
    writeback   = phase == 'writeback'

    # ── Layer boxes ───────────────────────────────────────────────────────────
    layer_box(ax, Ax0, MAT_Y, MAT_W, MAT_H,
              LBOX_MAT_EC, "Logical layout", MAT_Y+MAT_H+BOX_PAD+0.12, lfs=SFONT+2, lc="#888")
    layer_box(ax, VAx0, VRAM_Y, VRAM_W, VCH,
              LBOX_VRAM_EC, "VRAM",
              VRAM_Y+VCH+0.65+0.12, lfs=SFONT+2, lc="#555", vpad=0.65)
    # SMEM box (lavender)  — shifted down within GPU region
    smem_pad = BOX_PAD
    sy = SMEM_Y - 0.45   # draw offset: keeps VRAM_Y unchanged
    ax.add_patch(patches.FancyBboxPatch(
        (SAx0-smem_pad, sy-smem_pad*1.3), SMEM_W+2*smem_pad, SCH+smem_pad*2.3,
        boxstyle="round,pad=0.06", linewidth=2.2,
        edgecolor=SMEM_EC, facecolor=SMEM_BG, zorder=0))
    lbl(ax, SAx0+SMEM_W/2, sy+SCH+0.15,
        "SMEM", fs=SFONT+2, color=SMEM_EC, bold=True)
    # GPU chip boundary (dashed green) around SMEM + Threads
    gpu_x0 = min(SAx0, Tx[0])
    gpu_x1 = max(SAx0+SMEM_W, Tx[-1]+THR_W)
    gpu_boundary(ax, gpu_x0, GPU_Y_BOT, gpu_x1, GPU_Y_TOP)

    # ── Matrix A ──────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(K):
            flat = r*K+c
            if not writeback and flat in a_sl and phase in ('vram_hi','smem_load','thr_acc'):
                col = AMB_HI
            elif flat in prev_a or (writeback and flat in a_sl):
                col = AMB_LO
            else:
                col = IDLE_C
            dcell(ax, Ax0+c*CELL, MAT_Y+(M-1-r)*CELL, CELL, CELL, col, A[r,c])

    # Tile boxes on A
    for tkk in range(N_KTILES):
        bx = Ax0 + tkk*TILE_K*CELL
        ec = AMB_HI if tkk==kt and not writeback else "#CCCCCC"
        lw = 2.2 if tkk==kt and not writeback else 1.0
        ax.add_patch(patches.FancyBboxPatch(
            (bx-0.05, MAT_Y-0.05), TILE_K*CELL+0.10, M*CELL+0.10,
            boxstyle="round,pad=0.03", linewidth=lw,
            edgecolor=ec, facecolor="none", zorder=4))

    # ── Matrix B ──────────────────────────────────────────────────────────────
    for r in range(K):
        for c in range(N):
            flat_cm = c*K+r
            if not writeback and flat_cm in b_sl and phase in ('vram_hi','smem_load','thr_acc'):
                col = BLU_HI
            elif flat_cm in prev_b or (writeback and flat_cm in b_sl):
                col = BLU_LO
            else:
                col = IDLE_C
            dcell(ax, Bx0+c*CELL, MAT_Y+(K-1-r)*CELL, CELL, CELL, col, B[r,c])

    # Tile boxes on B
    for tkk in range(N_KTILES):
        by = MAT_Y + (K-(tkk+1)*TILE_K)*CELL
        ec = BLU_HI if tkk==kt and not writeback else "#CCCCCC"
        lw = 2.2 if tkk==kt and not writeback else 1.0
        ax.add_patch(patches.FancyBboxPatch(
            (Bx0-0.05, by-0.05), N*CELL+0.10, TILE_K*CELL+0.10,
            boxstyle="round,pad=0.03", linewidth=lw,
            edgecolor=ec, facecolor="none", zorder=4))

    # ── Matrix C ──────────────────────────────────────────────────────────────
    for r in range(M):
        for c in range(N):
            t = r*N+c
            if writeback:
                col, val, bd = GRN_LO, C[r,c], True
            else:
                col, val, bd = IDLE_C, f"C{t+1}", False
            dcell(ax, Cx0+c*CELL, MAT_Y+(M-1-r)*CELL, CELL, CELL, col, val, bold=bd)

    lbl(ax, Ax0+MA_W/2, MAT_Y - BOX_PAD*0.25, "A", va="top")
    lbl(ax, Bx0+MB_W/2, MAT_Y - BOX_PAD*0.25, "B", va="top")
    lbl(ax, Cx0+MC_W/2, MAT_Y - BOX_PAD*0.25, "C", va="top")

    # ── VRAM-A ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_a):
        x = VAx0 + i*(VCW+0.06)
        if not writeback and i in a_sl and phase in ('vram_hi','smem_load','thr_acc'):
            col = AMB_HI
        elif i in prev_a or (writeback and i in a_sl):
            col = AMB_LO
        else:
            col = IDLE_C
        dcell(ax, x, VRAM_Y, VCW, VCH, col, v, fs=VFONT)

    # ── VRAM-B ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_b):
        x = VBx0 + i*(VCW+0.06)
        if not writeback and i in b_sl and phase in ('vram_hi','smem_load','thr_acc'):
            col = BLU_HI
        elif i in prev_b or (writeback and i in b_sl):
            col = BLU_LO
        else:
            col = IDLE_C
        dcell(ax, x, VRAM_Y, VCW, VCH, col, v, fs=VFONT)

    # ── VRAM-C ────────────────────────────────────────────────────────────────
    for i, v in enumerate(vram_c):
        x = VCx0 + i*(VCW+0.06)
        if writeback:
            col, val, bd = GRN_HI, v, True
        else:
            col, val, bd = IDLE_C, f"C{i+1}", False
        dcell(ax, x, VRAM_Y, VCW, VCH, col, val, fs=VFONT, bold=bd)

    lbl(ax, VAx0+VA_W/2, VRAM_Y-BOX_PAD*1.1, "A  (row-major)", fs=SFONT+1, color="#555", bold=True)
    lbl(ax, VBx0+VB_W/2, VRAM_Y-BOX_PAD*1.1, "B  (col-major)", fs=SFONT+1, color="#555", bold=True)
    lbl(ax, VCx0+VC_W/2, VRAM_Y-BOX_PAD*1.1, "C  (row-major)", fs=SFONT+1, color="#555", bold=True)

    # ── SMEM A-tile ───────────────────────────────────────────────────────────
    for i in range(N_SMEM_A):
        x = SAx0 + i*(SCW+0.06)
        col = AMB_HI if smem_loaded else "#D0D0D0"
        val = a_val[i] if smem_loaded else None
        dcell(ax, x, sy, SCW, SCH, col, val, fs=VFONT, zo=3)

    # ── SMEM B-tile ───────────────────────────────────────────────────────────
    for i in range(N_SMEM_B):
        x = SBx0 + i*(SCW+0.06)
        col = BLU_HI if smem_loaded else "#D0D0D0"
        val = b_val[i] if smem_loaded else None
        dcell(ax, x, sy, SCW, SCH, col, val, fs=VFONT, zo=3)

    lbl(ax, SAx0+SA_W/2, sy-BOX_PAD*1.1, "A-tile", fs=SFONT+1, color=SMEM_EC, bold=True)
    lbl(ax, SBx0+SB_W/2, sy-BOX_PAD*1.1, "B-tile", fs=SFONT+1, color=SMEM_EC, bold=True)

    # ── Threads ───────────────────────────────────────────────────────────────
    for t in range(N_THR):
        x = Tx[t]
        if writeback:
            col, val = THR_DONE, str(vram_c[t])
        elif phase in ('smem_load','thr_acc') or (kt==1 and phase=='vram_hi'):
            col = THR_ACT if phase=='thr_acc' else "#FFD080"
            val = str(acc_vals[t]) if acc_vals[t]>0 else None
        else:
            col, val = THR_IDLE, None
        dcell(ax, x, THR_Y, THR_W, THR_H, col, val, fs=VFONT+1, bold=True)
        lbl(ax, x+THR_W/2, THR_Y-0.16, f"T{t}", fs=SFONT+1, color="#555",
            bold=False, va="top")

    lbl(ax, FW/2, THRLBL_Y, "Threads", fs=LFONT-1, color="#555", bold=True)

    if not writeback:
        lbl(ax, FW/2, Y_BOT+0.10, f"K-tile {kt+1} of {N_KTILES}",
            fs=SFONT+1, color="#999", bold=False)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white",
                edgecolor="none", bbox_inches=None)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Frames ────────────────────────────────────────────────────────────────────
frames, durations = [], []
def add(img, ms): frames.append(img); durations.append(ms)

acc = [0,0,0,0]
add(render(0, 'idle', acc), 2000)

for kt in range(N_KTILES):
    add(render(kt, 'vram_hi',   acc), 1000)
    add(render(kt, 'vram_hi',   acc), 500)
    add(render(kt, 'smem_load', acc), 1200)
    add(render(kt, 'smem_load', acc), 500)
    acc = partial_acc(kt)
    add(render(kt, 'thr_acc',   acc), 1200)
    add(render(kt, 'thr_acc',   acc), 600)

add(render(N_KTILES-1, 'writeback', acc), 1200)
add(render(N_KTILES-1, 'writeback', acc), 1000)
add(render(N_KTILES-1, 'writeback', acc), 3800)

frames[0].save(OUTPUT, save_all=True, append_images=frames[1:],
               duration=durations, loop=0, optimize=False)
total_s = sum(durations)/1000
print(f"✅  {OUTPUT}  —  {len(frames)} frames, {total_s:.1f}s per loop")

