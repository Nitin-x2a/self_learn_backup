"""
Render table images for article1.
Output: table_benchmark.png, table_data_comparison.png,
        table_memory_hierarchy.png, table_cutlass_hierarchy.png,
        table_tiling.png
Run: python render_tables.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HEADER_BG    = '#dde5ee'
ROW_BG       = ['#ffffff', '#f4f7fa']
BORDER_COLOR = '#c8d2dc'
HEADER_TEXT  = '#1a2638'
ROW_TEXT     = '#333333'


def render_table(filename, headers, rows, col_widths, figwidth=7.5):
    n_cols = len(headers)
    n_rows = len(rows)
    row_h   = 0.44
    head_h  = 0.48
    fig_h   = head_h + n_rows * row_h + 0.18

    fig, ax = plt.subplots(figsize=(figwidth, fig_h))
    ax.axis('off')

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc='left',
        loc='center',
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)

    # Header row
    for j in range(n_cols):
        cell = table[0, j]
        cell.set_facecolor(HEADER_BG)
        cell.set_text_props(fontweight='bold', color=HEADER_TEXT)
        cell.set_edgecolor(BORDER_COLOR)
        cell.set_height(head_h / fig_h)

    # Data rows
    for i in range(1, n_rows + 1):
        for j in range(n_cols):
            cell = table[i, j]
            cell.set_facecolor(ROW_BG[(i - 1) % 2])
            cell.set_text_props(color=ROW_TEXT)
            cell.set_edgecolor(BORDER_COLOR)
            cell.set_height(row_h / fig_h)

    fig.patch.set_facecolor('white')
    plt.savefig(filename, dpi=150, bbox_inches='tight',
                facecolor='white', pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {filename}")


TABLES = [
    (
        "table_benchmark.png",
        ["Implementation", "Time", "TFLOP/s", "% of Peak"],
        [
            ["Naive CUDA kernel", "1500 ms", "0.09", "1%"],
            ["cuBLAS",            "20 ms",   "7",    "70%"],
        ],
        [0.38, 0.20, 0.20, 0.22],
        6.5,
    ),
    (
        "table_data_comparison.png",
        ["", "Size", "Time at T4 bandwidth"],
        [
            ["A + B + C (total data)",       "192 MB", "0.6 ms"],
            ["Naive kernel actually fetches", "549 GB", "1500 ms"],
        ],
        [0.45, 0.23, 0.32],
        6.8,
    ),
    (
        "table_memory_hierarchy.png",
        ["Level", "Bandwidth", "Capacity", "Managed by"],
        [
            ["HBM (global memory)", "2 TB/s",   "16–80 GB",       "Driver / runtime"],
            ["L2 cache",            "12 TB/s",  "4–50 MB",        "Hardware (automatic)"],
            ["Shared memory",       "19 TB/s",  "48–228 KB per SM","Programmer (explicit)"],
            ["Registers",           "220 TB/s", "256 KB per SM",  "Compiler"],
        ],
        [0.27, 0.18, 0.28, 0.27],
        7.5,
    ),
    (
        "table_cutlass_hierarchy.png",
        ["CUTLASS abstraction", "Memory level", "Introduced in"],
        [
            ["GemmUniversal",             "Whole problem / HBM",        "Part 1 (this one)"],
            ["CollectiveMma + TiledCopy", "CTA tile / Shared memory",   "Part 2"],
            ["cute Layout + Swizzle",     "Layout within shared memory", "Part 3"],
            ["TiledMma / MmaAtom",        "Warp tile / Registers",       "Part 4"],
            ["Pipeline stages",           "Latency hiding across levels","Part 5"],
        ],
        [0.38, 0.38, 0.24],
        7.5,
    ),
    (
        "table_tiling.png",
        ["Tile size T", "Data moved", "Notes"],
        [
            ["1 (naive)",  "549 GB",  "Every float fetched N times"],
            ["32",         "17 GB",   "Common starting point"],
            ["128",        "4 GB",    "cuBLAS / CUTLASS range"],
            ["\u221e (ideal)", "192 MB", "Each float loaded exactly once"],
        ],
        [0.20, 0.20, 0.60],
        7.0,
    ),
]

for args in TABLES:
    render_table(*args)
