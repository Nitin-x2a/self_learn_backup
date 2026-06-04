# CUTLASS Medium Series — Comprehensive Plan

---

## Context for AI (read this first when starting a new chat)

This file is the master plan for a 5-article Medium series on **CUTLASS**. When drafting a new article:

1. **Read the existing drafts first** — Article 1 draft is in `article1/article1.md`. Match the tone before writing anything new.
2. **Series voice:** Direct, honest, no hype. Treat the reader as a competent engineer. Short sentences. No "buckle up!" energy.
3. **Check the Progress Tracker** (bottom of this file) to see what's done and what's next.
4. **Each article folder has exactly 3 files:**
   - `article.md` — clean, publish-ready draft. Nothing that isn't for readers.
   - `notes.md` — TODOs, ideas, benchmark placeholders, publish checklist. This is the working file.
   - `linkedin.md` — companion post, written after the article is fully finalized.
5. **Article-first, always.** The sequence is: draft article → editorial pass → all notes.md TODOs resolved → published on Medium → *then* LinkedIn. Never draft `linkedin.md` during the writing phase.
6. **Sharpen the axe** — Before publishing, do a full editorial pass: trim filler, fix tense, convert run-ons to bullets, active voice, cut anything that restates something already shown. Every sentence either adds new information or tightens existing ideas.
7. **Article is only ✅ when:** all `notes.md` TODOs are checked off, a thorough final proofread and deep refinement pass is complete, and the article is live on Medium. LinkedIn can remain a separate task — mark it done independently when posted.
8. **`<<<>>>` comment convention.** When reviewing articles, editorial comments are embedded directly in the markdown as `<<<comment>>>`. Square brackets `[text]` immediately after a comment identify the target passage. When addressing comments: act on every `<<<>>>`, remove both the marker and the brackets after resolving, then remove the comment itself. If the instruction is clear from context (e.g., "remove this line"), act on it without brackets needed.

### The mandate
- **Story-first, concept-driven.** Each article tells a story — a problem the engineer ran into, what it cost, and how CUTLASS solves it. The reader should feel the pain before they see the fix.
- **CUTLASS is the subject.** Raw CUDA appears as contrast: a code snippet, a line count, a war story. Not a tutorial.
- **GPU architecture as motivation only.** One or two paragraphs where a hardware fact directly explains a CUTLASS design choice. Don't teach GPU programming.
- **No performance-spine threading through every article.** Performance numbers are used where they tell a useful story. They aren't the narrative skeleton.
- **Honest tone.** If something is hard, say so. "This is where most engineers get stuck" is a better opener than a smooth explanation that pretends it was easy.

### Editorial vibe (derived from article 1 feedback)
- **Define before use.** Never introduce a term without first giving the reader a reason to care. Order: problem → why this concept exists → the concept's name. Not the other way around.
- **No long paragraphs.** If a paragraph exceeds 4–5 lines of plain text, break it up — bullets, a short table, numbered steps. Dense prose signals that structure is missing.
- **Step-by-step flow preferred.** When explaining how something works (kernel logic, tiling, memory movement), use numbered steps or a table, not a block of prose.
- **CUTLASS class names earn their introduction.** Before `CollectiveMma` appears, the reader should understand cooperative tile loading. The name then labels something they already grasped — not foreign jargon.
- **C++ templates as a feature, not a mystery.** When CUTLASS type declarations appear, briefly explain the mechanism: `using X = ...` is a compile-time type declaration, not a function call — no runtime overhead, no virtual dispatch. This makes the verbosity feel justified, not arbitrary.
- **Build, don't dump.** Each section should unlock the next. Concepts introduced in section 2 should be used to explain section 3. Don't front-load complexity.
- **Each What's Next bullet should feel like a building block.** Not "Part N covers X" — instead "you'll understand Y, which lets you see Z in Part N+1."

### What's been decided
- **GitHub repo name:** `cutlass-tutorial`
- **Notebooks:** Articles 3, 4, 5 each have a Colab notebook — hosted on GitHub, linked from Medium + LinkedIn
- **Target GPU:** A100 / SM80 (FP16 inputs, FP32 accumulation); notebook fallback for T4 / SM75
- **CUTLASS version:** 4.4.1 (February 2026) — series covers the 3.x C++ API, which is unchanged in 4.x
- **Performance reference:** naive CUDA = 0.76 TFLOP/s (~0.6% of A100 peak), cuBLAS = ~97 TFLOP/s (~77% peak)
- **API fact-checking resource:** `REFERENCE.md` at the repo root — class signatures, header paths, doc URLs, per-article relevance, common gotchas

---

> **Series Title:** *From Raw CUDA to CUTLASS: A Practical Guide for GPU Engineers*
> **Platform:** Medium (cross-posted to LinkedIn)
> **Target Audience:** ML engineers, CUDA developers, HPC practitioners familiar with GPU programming basics
> **Series Goal:** Build a complete mental model of CUTLASS from first principles — pain, concept, layout, internals, payoff

---

## GIF Strategy

All article GIFs are generated from Python scripts in the article's folder. Upload the `.gif` directly to Medium as an inline image (drag-and-drop, same as a static image).

### Toolchain
- **Packages:** `numpy`, `matplotlib`, `pillow` — all pre-installed in Colab; locally: `pip install numpy matplotlib pillow`
- **Output:** `.gif` saved alongside the script
- **To regenerate:** `python <script>.py` in the article folder

### Layer architecture (Part 1 diagrams)
All Part 1 GIFs use a **top-to-bottom layered layout** with a fixed visual vocabulary:

```
[ Logical layout ]   — matrices A, B, C as 2D grids (rows × cols on paper)
        ↕  large gap (GAP_V_MAT)
[ VRAM ]             — flat memory arrays (row-major / col-major labels below cells)
        ↕  gap (GAP_V)
[ SMEM ]             — on-chip tile slots (tiled_gif only; lavender box, purple border)
        ↕  gap (GAP_V)
[ Threads ]          — T0…T3 thread boxes showing accumulator value
```

The SMEM + Threads region is wrapped in a **dashed green "GPU (on-chip)"** boundary box to make clear what lives on-chip vs off. VRAM sits outside and above this box with a deliberate visual gap.

### Design conventions (keep consistent across all GIFs)
| Parameter | Value (naive) | Value (tiled) |
|---|---|---|
| `CELL` (matrix cell size) | `0.78` | `0.78` |
| `VCW / VCH` (VRAM cell) | `0.66 / 0.58` | `0.64 / 0.56` |
| `SCW / SCH` (SMEM cell) | n/a | `0.66 / 0.56` |
| `FONT` (matrix cell text) | 14 pt | 18 pt |
| `LFONT` (section headers A/B/C, "Threads") | 17 pt bold | 22 pt bold |
| `VFONT` (VRAM/SMEM cell values) | 13 pt | 14 pt |
| `SFONT` (sub-labels: "row-major", "A-tile") | 12 pt bold | 16 pt bold |
| `BOX_PAD` (layer box inset padding) | 0.40 | 0.40 |
| `GAP_V` (vertical gap between layers) | 2.60 | 2.60 |
| `GAP_V_MAT` (logical layout → VRAM gap) | 3.10 | 3.10 |
| `figsize` multiplier | `0.95` | `0.95` |
| DPI | 100 | 100 |
| Loop | `loop=0` | `loop=0` |

**Why tiled uses bigger FONT/LFONT:** tiled's canvas is ~30% taller (extra SMEM layer). At the same figsize multiplier (0.95), the canvas scales down more when displayed at a fixed Medium width. Fonts are boosted ~30% to compensate so text appears the same visual weight in both GIFs.

**VFONT stays close to naive** (14 vs 13) because cell values must fit inside small cells (`VCW=0.64, VCH=0.56`). Do not set `VFONT > 15` for these cell sizes — values will overflow.

### Color system
| Role | Hex | Used for |
|---|---|---|
| Active A cells | `#FF8C00` AMB_HI | Highlighted A row / SMEM A-tile loading |
| Done A cells | `#FFE0B2` AMB_LO | Previously used A cells |
| Active B cells | `#1E90FF` BLU_HI | Highlighted B col / SMEM B-tile loading |
| Done B cells | `#BBDEFB` BLU_LO | Previously used B cells |
| Result / writeback | `#4CAF73` GRN_HI | VRAM-C on writeback, thread done |
| Done result cells | `#C8E6C9` GRN_LO | C matrix after writeback |
| Idle cells | `#E8E8E8` IDLE_C | Cells not yet touched |
| SMEM background | `#EDEDFF` | Lavender fill for SMEM layer box |
| SMEM border | `#7B7BC8` | Purple border for SMEM box |
| GPU boundary | `#43A047` GPU_EC | Dashed green box around on-chip region |
| Layer box fill | `#FAFAFA` LBOX_BG | Background of Logical layout / VRAM boxes |

### Label clearance rules
The `layer_box` helper draws the FancyBboxPatch with:
- **Bottom edge** at `y0 - BOX_PAD*1.3`
- **Top edge** at `y0 + h + BOX_PAD*1.3`

At `BOX_PAD=0.40`, 1pt of label text ≈ 0.0043 data units (at 100 DPI, figsize 0.95, FW≈9).
A 22pt label is ~0.33 data units tall. A 18pt label is ~0.27 data units tall.

**Top labels** (`va="bottom"`) — label anchor must clear the top border:
```python
# Minimum safe offset from content top to label anchor:
# label_y = y0 + h + BOX_PAD + OFFSET
# Box top edge = y0 + h + BOX_PAD*1.3
# Required: OFFSET > BOX_PAD*0.3 + text_height ≈ 0.12 + 0.27 = 0.39
# Use OFFSET = 0.45 for comfortable clearance
label_y = y0 + h + BOX_PAD + 0.45
```

**Bottom labels inside box** (`va="top"`) — anchor must sit high enough that text clears bottom border:
```python
# Box bottom edge = y0 - BOX_PAD*1.3 = y0 - 0.52
# Text descends from anchor by ~text_height (~0.33 for LFONT=22)
# Need: anchor - text_height > box_bottom + margin
# → anchor > y0 - 0.52 + 0.33 + 0.05 = y0 - 0.14
# Use: anchor = y0 - BOX_PAD*0.25 = y0 - 0.10
lbl(ax, cx, y0 - BOX_PAD*0.25, txt, va="top")
```

**Sub-labels below cells** (`va="bottom"`) — these sit inside the box's bottom region:
```python
# Box bottom edge = y0 - BOX_PAD*1.3 = y0 - 0.52
# Label anchor at y0 - BOX_PAD*0.8 = y0 - 0.32 (above border by 0.20)
# Text extends upward — safe as long as anchor > box_bottom
lbl(ax, cx, y0 - BOX_PAD*0.8, txt, fs=SFONT+1, va="bottom")
```

### A/B/C label placement
Labels "A", "B", "C" sit **inside the bottom** of the Logical layout box:
```python
lbl(ax, Ax0+MA_W/2, MAT_Y - BOX_PAD*0.25, "A", va="top")  # anchor just below cell bottom
```
VRAM sub-labels ("A (row-major)" etc.) sit inside the bottom of the VRAM layer box:
```python
lbl(ax, VAx0+VA_W/2, VRAM_Y - BOX_PAD*0.8, "A  (row-major)", fs=SFONT+1, color="#555", bold=True)
```
**Do not** add row/col-major labels to the Logical layout layer — those belong in the VRAM row only.

### GPU chip boundary
```python
GPU_Y_BOT = THR_Y - BOX_PAD * 1.1
# naive: wraps Threads only
GPU_Y_TOP = THR_Y + THR_H + BOX_PAD          # flush to thread content top
# tiled: wraps SMEM + Threads
GPU_Y_TOP = SMEM_Y + SCH + BOX_PAD            # flush to SMEM content top
GPU_PAD   = BOX_PAD * 1.5
```
The `gpu_boundary()` helper auto-computes the label position:
```python
box_top = y_top + GPU_PAD * 0.6   # actual drawn top edge of the FancyBboxPatch
lbl(..., box_top + 0.20, "GPU  (on-chip)", ...)  # always 0.20 above the border
```
Do **not** pass `label_y` as a separate argument — it must be computed from the actual box edge inside the function to prevent collision regardless of what constants change.

### Animation pacing (Part 1 style)
```
Intro idle hold:    2000 ms
Load flash:         1200 ms
Load hold:           500 ms
Acc / thr_acc:       900–1200 ms
Acc hold:            500–600 ms
Writeback:          1200 ms
Writeback hold 1:   1000 ms
Outro hold:         3800 ms
```

### GIF inventory
| GIF | Article | Script | Status | Description |
|---|---|---|---|---|
| `matmul.gif` | Part 1 | `article1/matmul_gif.py` | ✅ Done | Dot-product animation: row×col, products building, result into C |
| `naive.gif` | Part 1 | `article1/naive_gif.py` | ✅ Done | 3-layer (Matrices/VRAM/Threads) — threads fire one at a time illustrating re-fetch |
| `tiled.gif` | Part 1 | `article1/tiled_gif.py` | ✅ Done | 4-layer (Matrices/VRAM/SMEM/Threads) — 2 K-tile steps, partial acc in registers |
| `tiling.gif` | Part 2 | `article2/tiling_gif.py` | ⬜ Not started | CTA tile loading shared memory, reuse loop |
| `layout.gif` | Part 3 | `article3/layout_gif.py` | ⬜ Not started | Coord→offset mapping, bank conflict before/after swizzle |
| `thread_layout.gif` | Part 4 | `article4/thread_layout_gif.py` | ⬜ Not started | Thread ownership of C fragment, warp tile |

### Implementation tips
- Fix `figsize`, `xlim`, `ylim` identically across all frames — PIL can otherwise crop inconsistently
- Use `Image.open(buf).copy()` before closing the buffer to avoid PIL lazy-load issues
- Use `optimize=False` in `save()` — keeps frame sizes uniform, better looping
- Keep scripts self-contained (no external assets) so they run cleanly in Colab
- `ax.set_aspect("equal")` is required — coordinate units map 1:1 to visual units
- **Never set VFONT > 15 for VCW=0.64, VCH=0.56 cells** — values overflow
- **Taller diagrams (more layers) appear smaller at same figsize** — compensate with larger FONT/LFONT, not larger figsize (larger figsize makes it worse when Medium scales the image down to fit column width)
- **All label clearances must be verified algebraically** — see Label clearance rules above. The box border is at `y0 ± BOX_PAD*1.3`, not `y0 ± BOX_PAD`. Add at least `0.45` offset to clear a 22pt top label; use `BOX_PAD*0.25` factor for bottom-of-box labels

---

## HTML Export & Medium Import Workflow

Each article is published to Medium via HTML import. The HTML is the only format Medium renders faithfully (inline code, tables, and code blocks all survive). Never paste markdown directly — Medium's markdown import mangles tables and code fences.

### Files per article
| File | Location | Purpose |
|------|----------|---------|
| `articleN.md` | `cutlass-articles-writing/articleN/` | Master source of truth — all edits happen here |
| `cutlass-explained.html` | `cutlass-articles-writing/articleN/` | Web-ready export, generated from the MD |
| `articles/cutlass-explained.html` | `cutlass-tutorial/articles/` | Public copy served via GitHub Pages for Medium import |

**Rule:** Edit `articleN.md` only. When the article is finalized, regenerate the HTML from it, copy to the public repo, and push both. Never edit the HTML to fix content — fix the source MD first.

### HTML export checklist (per article)
1. Final editorial pass on `articleN.md` — all `<<<>>>` comments resolved, notes.md TODOs checked off.
2. Open the previous article's `cutlass-explained.html` as the template (copy it, update content):
   - `<title>` and `<h1>` — article title
   - All `<h2>`, `<h3>`, `<p>`, `<ul>`, `<table>` — paste from finalized MD
   - Code blocks — `<pre><code class="language-cpp">...</code></pre>` (Highlight.js handles highlighting)
   - Formula images — replace `$$...$$` blocks with `<img src="..." alt="formula">` pointing to public asset URL
   - GIFs — replace `*(insert X.gif here)*` placeholders with `<img src="..." alt="...">` pointing to public asset URL
3. Asset URLs: `https://raw.githubusercontent.com/Nitin-x2a/cutlass-tutorial/main/assets/articleN/<file>`
4. Copy HTML to `cutlass-tutorial/articles/` (overwrite), then push both repos:
   ```powershell
   Copy-Item "cutlass-articles-writing\articleN\cutlass-explained.html" `
             -Destination "cutlass-tutorial\articles\cutlass-explained.html" -Force
   cd cutlass-tutorial
   git add articles/cutlass-explained.html; git commit -m "articleN: publish-ready HTML"; git push
   cd ..\cutlass-articles-writing
   git add articleN\articleN.md articleN\cutlass-explained.html
   git commit -m "articleN: finalize draft and HTML"; git push
   ```
5. Medium import URL: `https://nitin-x2a.github.io/cutlass-tutorial/articles/cutlass-explained.html`
   - Go to `medium.com/p/import` → paste URL → import → review → publish.

### Highlight.js (already in template)
Highlight.js 11.9.0 (GitHub theme) loaded via CDN at the bottom of `<body>`. All `<code class="language-cpp">` blocks are auto-highlighted on page load. No changes needed unless upgrading.

### `.aside` CSS class
Footnotes and asides use `<p class="aside">`. Applies lighter text + left border via the embedded `<style>` block. Use for benchmark caveats, version notes, hardware footnotes.

### Assets
All media (GIFs, formula PNGs) lives in `cutlass-tutorial/assets/articleN/`. Hotlinked by the HTML — never rename or delete after publishing.

Formula PNGs are generated by `articleN/render_formulas.py`. Run:
```
python render_formulas.py
```
Copy output PNGs to `cutlass-tutorial/assets/articleN/` and push.

---

## Series Overview

| # | Title | Core concept | Hook |
|---|-------|-------------|------|
| 0 | The Hook *(bonus, after Part 5)* | Karpathy's autoresearch + CUTLASS kernel — what agents find and what they can't explain | *"We built the kernel across 5 parts. Then I pointed an AI agent at it. Here's what it found — and what it couldn't explain."* |
| 1 | The Why | What CUTLASS is; the template hierarchy | *"I spent three days on a tiled CUDA GEMM. CUTLASS does the same thing with a type declaration."* |
| 2 | The Mental Model | GPU memory hierarchy → tiling → how CUTLASS maps to hardware | *"CUTLASS confused me until I stopped reading the code and started drawing the memory hierarchy."* |
| 3 | Layouts | cute Layout: Shape, Stride, Swizzle | *"A Layout isn't just a way to index memory. It's a way to guarantee that correct indexing is also fast indexing."* |
| 4 | The Hard Part | Thread value layouts, TiledMma, MmaAtom | *"Every CUTLASS tutorial I found glossed over thread value layouts. Here's the honest version."* |
| 5 | The Payoff | Full CUTLASS 3.x kernel — everything assembled | *"Four articles of mental model. This one is where we write the kernel."* |

---

## Series Overview (detail)

| # | CUTLASS concept | GPU hardware context (brief) | Narrative arc |
| 1 | What CUTLASS is; the template hierarchy | GPU memory has levels; naive GEMM ignores them | Pain of raw CUDA → what CUTLASS solves → side-by-side |
| 2 | `CollectiveMma`, `TiledCopy` | Shared memory: fast, on-chip, scoped to a CTA | Mental model: hierarchy → tiling → CUTLASS class map |
| 3 | `cute` Layout: Shape, Stride, Swizzle | Bank conflicts: serialization from bad layout | Tensor algebra → from guesswork to declared types |
| 4 | `TiledMma`, `MmaAtom`, `partition_C` | Tensor Cores: warp-level matrix instruction | Thread value layouts: the part everyone glosses over |
| 5 | Full CUTLASS 3.x kernel: pipeline + epilogue | Latency hiding: overlap compute and memory | Everything assembled → annotated kernel + Colab notebook |

---

## Article 0 (Bonus, after Part 5) — The Retrospective

**Title:** *"We built a CUTLASS kernel from scratch. Then I pointed an AI agent at it. Here’s what it found — and what it couldn’t explain."*  
**File:** `article0/` *(to be drafted after Part 5 is published)*

### Why this exists
Karpathy’s autoresearch repo (March 2026) demonstrated an agent autonomously running 100+ ML experiments overnight, finding real improvements without human intervention. This article is the retrospective payoff: we spent 5 parts building the mental model, now we hand the kernel to an agent and see what it does with it — and where understanding beats automation.

**Timing:** draft and publish after Part 5. Requires `gemm_f16_sm80.cu` to be in final runnable state.

### What this article does
Clone Karpathy’s autoresearch repo, wire it to the `gemm_f16_sm80.cu` kernel from Part 5, and let it run. Report honestly what the agent finds — tile sizes, pipeline depth, scheduling choices — then show exactly where it hits the wall: it can measure that something works, but it has no model of *why*. The reader, having finished Parts 1–5, can explain every result the agent produces.

### Structure
1. **Hook:** We spent 5 parts building the mental model. Here’s what happens when you hand the finished kernel to an agent and let it run overnight.
2. **The setup:** Clone autoresearch, swap in `gemm_f16_sm80.cu`, define one metric (TFLOP/s or kernel time). Let it run for a fixed budget.
3. **What the agent found:** Concrete results — which changes improved performance, which didn’t. Be specific: tile shape `128×128×64` vs `128×128×32`, pipeline stages, etc.
4. **Where it hit the wall:** A bank conflict fix is invisible to the agent — it can’t see the hardware counters. It can change a stride; it can’t know that `+1` padding matters because 32 banks serialize. Show a concrete case.
5. **The gap:** The agent performs search over configuration space. It doesn’t have a theory of the memory hierarchy. The reader now does.
6. **Closing:** "Autoresearch can find that something works. Parts 1–5 explain why."

### Practical requirements
- **Karpathy’s repo:** verify current repo name/URL before drafting
- **Integration:** autoresearch expects a script with one scalar metric; adapt `gemm_f16_sm80.cu` via a thin Python wrapper measuring TFLOP/s
- **Run budget:** overnight / fixed number of experiments
- **Honesty note:** if the agent finds nothing meaningful, that’s also the story. Don’t manufacture drama.

### LinkedIn Hook
> "We built a CUTLASS kernel from scratch across 5 parts. Then I pointed an AI agent at it and let it run overnight. Here’s what it found — and exactly where it hit the wall."

### Key Takeaways
- Autoresearch and deep kernel knowledge are complementary, not competing
- Agents can find *that* something works; they can’t explain *why*
- The gap between measurement and understanding is where GPU engineers live

---

## Article 1 — The Why

**Title:** *"CUTLASS — Between cuBLAS and Raw CUDA"*
**File:** `article1/article1.md` *(drafted)*

### What this article does
Opens with the pain: writing a tiled CUDA GEMM is a multi-day exercise in bank conflicts, synchronization bugs, and index arithmetic that nobody wants to maintain. Then shows the CUTLASS equivalent. Then explains what CUTLASS actually is: a framework of composable C++ templates — not a library, not a black box, and not as intimidating as it looks.

### Structure
1. **Hook:** The war story. Three days, shared memory, `__syncthreads()` in the wrong place, bank conflicts, index math everywhere. It works. You don't want to touch it.
2. **The CUTLASS side-by-side:** Here is the same tiling strategy as a CUTLASS type declaration. Same intent, 5 lines vs. 120.
3. **What CUTLASS is:** Composable templates. You declare intent; CUTLASS generates the kernel. It sits between cuBLAS (black box) and raw CUDA (everything manual). The hierarchy: `GemmUniversal` → `CollectiveMma` → `TiledMma` → `MmaAtom`.
4. **The kernel assembly preview:** Show the 4-step builder pattern (`CollectiveBuilder` → `DefaultEpilogue` → `GemmKernel` → `GemmUniversalAdapter`) as a type-only code block. "Every step of this will make sense by Article 5."
5. **What comes next:** One paragraph roadmap of Articles 2–5.

### Raw CUDA role
The naive kernel appears once as a code block — as the baseline, not as the lesson. Don't explain it step by step.

### LinkedIn Hook
> "I spent three days getting a tiled CUDA GEMM kernel to work. Bank conflicts, synchronization bugs, a `__syncthreads()` in the wrong place. CUTLASS does the same tiling with a type declaration. Here's what I wish I'd known."

### Key Takeaways
- CUTLASS = composable templates, not a function you call
- Raw CUDA tiling is correct but unmaintainable at scale
- The template hierarchy is the map for the whole series

---

## Article 2 — The Mental Model

**Title:** *"The mental model that makes CUTLASS click"*
**File:** `article2/` *(to be drafted)*

### What this article does
The reader has seen the CUTLASS declaration from Article 1 but doesn't fully understand it yet. This article gives them the mental model: GPU memory is a hierarchy, tiling is the strategy for climbing it, and every class in CUTLASS lives at one level of that hierarchy. Once that map exists in the reader's head, the API stops being arbitrary.

### Structure
1. **Hook:** "CUTLASS confused me until I stopped reading the code and started drawing the memory hierarchy."
2. **The hierarchy:** HBM → L2 → shared memory → registers. Each level: bandwidth, latency, capacity, who manages it. One table, one ASCII diagram.
3. **Tiling as strategy:** A CTA loads a tile into shared memory and reuses it K times. The reuse ratio is the win. Show the arithmetic.
4. **CUTLASS as the hierarchy made explicit:** Every class maps to one level.
   - `GemmUniversal` — whole problem
   - `CollectiveMma` + `TiledCopy` — CTA / shared memory
   - `TiledMma` + `MmaAtom` — warp / registers
5. **`CollectiveMma` + `TiledCopy` via the builder:** Introduce through the `CollectiveBuilder` API — the simpler, readable entry point. Map each builder argument to the memory hierarchy level it controls (arch tag → GPU, tile shape → CTA, element type → data path). The full expert `CollectiveMma` 15-parameter signature belongs in Article 5; here we build intuition.
6. **Raw CUDA contrast:** "This is ~120 lines in raw CUDA. In CUTLASS it's a type declaration." Line counts only.

### LinkedIn Hook
> "CUTLASS confused me until I stopped reading the code and started drawing the memory hierarchy. Every class in CUTLASS is one row in that diagram."

### Key Takeaways
- GPU memory hierarchy is why tiling exists
- Each CUTLASS class lives at one level of the hierarchy
- `CollectiveMma` = CTA tile; `TiledCopy` = how threads cooperatively load it

---

## Article 3 — Layouts

**Title:** *"CUTLASS layouts — from tensor algebra to GPU memory"*
**File:** `article3/` *(to be drafted)*
**Notebook:** `article3/layouts_notebook.ipynb`

### What this article does
`cute` layouts are the algebra that underlies all of CUTLASS 3.x. This article makes them concrete — what Shape and Stride mean, how logical coordinates map to physical offsets, and how Swizzle turns bank-conflict-prone access patterns into bank-conflict-free ones. The notebook visualizes it.

### Structure
1. **Hook:** "The moment CUTLASS layouts clicked for me: a Layout isn't just a way to index memory. It's a way to guarantee that correct indexing is *also* fast indexing."
2. **What a Layout is:** `(Shape, Stride)` — a mapping from logical coordinates to physical memory offsets. Row-major, column-major as examples. Notebook: coord→offset table for a 4×8 matrix.
3. **Why layout determines performance:** Shared memory bank conflicts. 32 banks, threads in a warp hitting the same bank serialize. The access pattern — which is the layout — determines whether this happens.
4. **Swizzle:** A layout transform that reorders elements to spread threads across banks. Before/after bank conflict comparison. No index math to write — declare the swizzle, CUTLASS handles it.
5. **Vectorized loads fall out of the layout:** How `TiledCopy` with the right layout naturally issues 128-bit load instructions. No `reinterpret_cast` required.
6. **Raw CUDA contrast (2 lines):** "`+1` padding hack and `reinterpret_cast<float4*>`. Works, but it's guesswork. In CUTLASS: declare the layout."

### Notebook: `layouts_notebook.ipynb`
- Visualize coord→offset for row-major, col-major, swizzled layouts
- Bank conflict map: which bank does each thread in a warp hit?
- Before/after swizzle: bank conflict metric

### LinkedIn Hook
> "The moment CUTLASS layouts clicked for me: a Layout isn't just a way to index memory. It's a way to guarantee that correct indexing is also fast indexing."

### Key Takeaways
- `cute` Layout = `(Shape, Stride)` — determines every memory access pattern in CUTLASS
- `Swizzle` is a layout transform that mathematically eliminates bank conflicts
- Vectorized loads fall out of the layout; no casts required

---

## Article 4 — The Hard Part

**Title:** *"Thread value layouts and compositions — where most engineers struggle"*
**File:** `article4/` *(to be drafted)*
**Notebook:** `article4/thread_layouts_notebook.ipynb`

### What this article does
This is the most technically dense article in the series. Thread value layouts — which thread holds which element of the output fragment — are the thing every CUTLASS tutorial glosses over. This is the honest version. `MmaAtom`, `TiledMma`, `partition_C`: what they are, why they're designed this way, and how to read the types without guessing.

### Structure
1. **Hook:** "Every CUTLASS tutorial I found glossed over thread value layouts. Probably because they're genuinely hard. Here's the honest version — the part where most engineers get stuck."
2. **Tensor Cores briefly:** `mma.sync` — a warp-level instruction, 16×8×16 matrix multiply in one step, ~8× throughput vs. FP32 FMAs. The catch: the 32 threads collectively hold the fragments, and the mapping from thread index to matrix position is hardware-defined.
3. **`MmaAtom`:** Wraps the hardware instruction and makes the thread/value layout explicit. Decode `SM80_16x8x16_F16F16F16F16_TN` step by step.
4. **Visualize the fragment layout:** Notebook diagram — which thread holds which element of the 16×8 output tile. This is the thing `wmma` leaves implicit.
5. **`TiledMma`:** Tiles the atom across a warp and multiple instructions. Walk through the type declaration and how to read the resulting tile shape.
6. **`partition_C`:** Given a tile of C, split it into per-thread register fragments. One concrete example with actual coordinates.
7. **Common mistake and fix:** Mismatched tile shapes. Show the error, show the fix.
8. **Raw CUDA contrast:** "The `wmma` API exists for this. Fragments are implicit — you trust the hardware mapping is correct. Here the layout is a type you can inspect."

### Notebook: `thread_layouts_notebook.ipynb`
- SM80 `MmaAtom` thread/value layout visualization
- Given thread ID + value index → find output matrix coordinate
- Common mistake: tile shape mismatch → compile error + fix

### LinkedIn Hook
> "Every CUTLASS tutorial I found glossed over thread value layouts. Probably because they're genuinely hard. Here's the honest version — the part where most engineers get stuck."

### Key Takeaways
- `MmaAtom` = hardware instruction + its thread/value layout, made explicit
- `TiledMma` tiles the atom to fill a warp tile
- `partition_C` maps per-thread register space onto the output matrix

---

## Article 5 — The Payoff

**Title:** *"Writing your first CUTLASS kernel — complete walkthrough"*
**File:** `article5/` *(to be drafted)*
**Notebook:** `article5/walkthrough_notebook.ipynb`

### What this article does
Four articles of building the mental model. This one writes the kernel. Every concept from Articles 1–4 appears in the final kernel — labelled, cross-referenced, readable. Fully runnable Colab notebook on free-tier T4.

### Structure
1. **Hook:** "Four articles of building the mental model. This one is where we write the kernel. Everything from Articles 1–4 clicks into place — and for the first time, the template declaration from Article 1 is completely readable."
2. **Assemble using the 4-step pattern** (each step labelled with the article that explained it):
   - **Step 1** `CollectiveBuilder` → `CollectiveOp` — tile shape, types, pipeline (Articles 1–3); then open the builder's output to show the full expert-mode `CollectiveMma` template — every parameter should now be readable (Articles 2–4)
   - **Step 2** `DefaultEpilogue` with `LinearCombination` — αA×B + βC
   - **Step 3** `GemmUniversal<Shape, Mainloop, Epilogue>` — stateless kernel
   - **Step 4** `GemmUniversalAdapter<GemmKernel>` — stateful host handle; maps Arguments → Params, launches grid
3. **The full annotated kernel:** Every section labelled and cross-referenced. Reader should be able to point at any line and trace it back to the article where it was introduced.
4. **Colab notebook:** build → launch → correctness check vs. cuBLAS → measure TFLOP/s → basic profiler walkthrough. Primary target SM80 (A100 Colab session). Notebook includes an SM75 (T4, free-tier) fallback variant with inline notes on differences.
5. **Where CUTLASS goes from here:** Hopper (TMA, warp-specialized pipelines), custom epilogues, fused kernels. One paragraph, signposts only.

### Source files in `article5/`
- `gemm_f16_sm80.cu` — full annotated kernel
- `CMakeLists.txt`
- `verify.py` — correctness check vs. cuBLAS
- `profile.sh` — `ncu` invocation
- `walkthrough_notebook.ipynb`

### LinkedIn Hook
> "Four articles of building mental model. This one is where we write the kernel. Everything from Articles 1–4 clicks into place — and for the first time, the template declaration from Article 1 is completely readable."

### Key Takeaways
- A CUTLASS kernel is every concept from this series assembled in one place
- The pipeline stages are what close the gap between "correct" and "fast"
- The same pattern extends to Hopper, custom epilogues, and fused kernels

---

## Cross-Cutting Concerns

### Visual / Diagram Strategy
Each article should have 2–4 key visuals. Recommended tools:
- **ASCII diagrams** — for memory hierarchy, tiling decomposition (renders in Medium)
- **Python `matplotlib`** — for layout coordinate maps (in notebooks)
- **Lucidchart / Excalidraw** — for architecture diagrams (export as PNG)
- **`cute::print_layout`** — for actual CUTLASS layout visualization

### Notebook Strategy
- Articles 3, 4, 5 each have an associated Colab notebook
- Notebooks are self-contained and runnable on free-tier Colab (T4 GPU)
- Link from Medium article + LinkedIn post
- Host on GitHub (see name options below)
- **Sequencing: notebook is drafted after the article is finalized**, not during. The article defines what the notebook demonstrates; the notebook makes it interactive.
- **Article folder structure:** each article folder contains exactly three files: `article.md` (clean, publish-ready), `notes.md` (TODOs, publish checklist, benchmark placeholders, ideas), `linkedin.md` (companion post, drafted last). Nothing that isn't for readers goes in `article.md`.

### Notebook Authoring Guidelines
- **Structure:** Each notebook opens with a markdown cell stating what it covers and which article it accompanies. Then: environment setup → concept cells (markdown + code pairs) → correctness check → measurement.
- **Cell ratio:** Roughly 1 markdown cell per 1–2 code cells. Markdown explains *why*; code shows *what*.
- **SM75 fallback:** Where the primary implementation targets SM80 (A100), include a clearly marked fallback cell for SM75 (T4, free-tier Colab). Add an inline comment noting any capability differences (e.g., no async copy, lower shared memory).
- **Correctness check:** Every notebook that runs a kernel must compare output against `torch.matmul` or cuBLAS and print max absolute error. Threshold: < 1e-2 for FP16 accumulation.
- **Testing before publish:** Run the full notebook top-to-bottom on a fresh Colab session (Runtime → Disconnect and delete runtime → Run all) before adding the Colab link to Medium or updating the Notebook Tracker.
- **Opening Colab:** Readers click the "Open in Colab" badge in the GitHub README (works once repo is public). Colab badges only work on public repos — keep them hidden until go-live.

**Standard opening cell (all notebooks):**  
Fetch CUTLASS headers (same sparse clone as `setup_colab.ipynb` Step 2). Fast on repeat runs because the path check short-circuits.
```python
import os, subprocess

cutlass_dir = '/tmp/cutlass'
if not os.path.exists(os.path.join(cutlass_dir, 'include', 'cute', 'layout.hpp')):
    cmds = [
        ['git', 'clone', '--depth=1', '--filter=blob:none', '--sparse',
         '--branch', 'v4.4.1', 'https://github.com/NVIDIA/cutlass.git', cutlass_dir],
        ['git', '-C', cutlass_dir, 'sparse-checkout', 'set', 'include'],
        ['git', '-C', cutlass_dir, 'checkout'],
    ]
    for cmd in cmds:
        subprocess.run(cmd, check=True, capture_output=True)
print("✅ CUTLASS headers ready")
```

**Notebooks that need `src/` (article 5 only):**  
Clone the repo into `/content/` at the top of the notebook. Shallow clone so it's fast.
```python
import os, subprocess
if not os.path.exists('/content/cutlass-tutorial'):
    subprocess.run(['git', 'clone', '--depth=1',
                    'https://github.com/Nitin-x2a/cutlass-tutorial.git',
                    '/content/cutlass-tutorial'], check=True)
print("✅ Repo ready — src/ available at /content/cutlass-tutorial/src/")
```
Then compile: `nvcc -O2 -I/tmp/cutlass/include -o /tmp/gemm /content/cutlass-tutorial/src/gemm_f16_sm80.cu`

### Colab Environment Setup — One-Time Setup Notebook
Rather than repeating environment setup in every notebook, use a **single `setup_colab.ipynb`** at the repo root. Readers run it once; it persists everything to their Google Drive. Per-article notebooks then just mount Drive and import from there.

**What `setup_colab.ipynb` does (in order):**
1. **Mount Google Drive** — `drive.mount('/content/drive')`
2. **Clone the repo into Drive** — clones `cutlass-tutorial` into `MyDrive/cutlass-tutorial/` so it persists across sessions
3. **Verify GPU** — prints `torch.cuda.get_device_capability()` and warns if below SM75 (T4)
4. **Verify CUTLASS headers are accessible** — `#include <cute/layout.hpp>` compile check via a minimal `nvcc` invocation
5. **Run a smoke-test and benchmark** — compiles and runs the naive GEMM from Article 1, then runs a cuBLAS baseline on the same problem size ($M=N=K=4096$). Prints wall time, TFLOP/s, and % of GPU peak for both. Output should match (within variance) the table in Article 1, or show the reader their actual GPU’s numbers if they’re on a different card.
6. **Print a success message** with a link to Article 3's notebook as the next step

**Per-article notebook first cell** (standard, all notebooks follow this):
```python
from google.colab import drive
drive.mount('/content/drive')
import sys
sys.path.insert(0, '/content/drive/MyDrive/cutlass-tutorial')
# If this fails, run setup_colab.ipynb first: <link>
```

**Where to reference the setup notebook:**
- **Article 1** — add a short paragraph near the end: *"Before you follow along with the code in Articles 3–5, run the one-time setup notebook. It mounts your Drive, clones the repo, and confirms CUTLASS is working on your GPU. Link: [setup_colab.ipynb]."*
- **Article 3's notebook** — opening markdown cell includes: *"Prerequisite: run `setup_colab.ipynb` once if you haven't already."*
- **GitHub README** — setup notebook is the first link under the Notebooks section, above the per-article links

**Required runtime:** GPU (T4 minimum). Add to the setup notebook's opening cell prominently.

### GitHub Repo Name — Options

Pick one based on how you want the repo to be discovered:

| Name | Vibe | Best if... |
|------|------|------------|
| **`cutlass-tutorial`** | Journey / progression | You want to attract CUDA devs looking to level up |
| **`cutlass-tutorial`** | Practical, beginner-friendly | You want broad discoverability |
| **`gemm-deep-dive`** | Technical, focused | You want HPC/ML engineers specifically |
| **`cute-and-cutlass`** | Specific to the `cute` algebra angle | You want to own the `cute` tutorial niche |
| **`gpu-gemm-guide`** | Neutral, searchable | You want long-tail SEO on GitHub |

**Recommendation: `cutlass-tutorial`** — it tells a story, matches the series arc, and is easy to remember and share.

### GitHub Setup Checklist
✅ Repo is live (private) at `https://github.com/Nitin-x2a/cutlass-tutorial`.  
Keep it private until all articles are drafted. Make public when ready to publish Article 1.

1. ✅ Repo created: `cutlass-tutorial` — private, no default README.
2. ✅ `README.md` contains: series description, article table (Medium links filled in as articles publish), requirements, Colab badge for `setup_colab.ipynb`, notebooks section.
3. ✅ "Open in Colab" badge uses `Nitin-x2a` as the GitHub username. Badge format:
   `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nitin-x2a/cutlass-tutorial/blob/main/notebooks/<notebook>.ipynb)`
4. ✅ `setup_colab.ipynb` is the reader entry point — opens directly from Colab. Steps: mount Drive + clone repo → GPU check → CUTLASS headers → Part 1 benchmark.
5. Each Medium article should link to the GitHub repo. Each notebook should link back to the corresponding Medium article in its opening markdown cell.
6. Make repo public before Article 1 goes live.

### GitHub Commit Strategy

Keep the public repo history clean and minimal. The rule: **one commit per article or notebook**. No "fix typo" commits.

- **Editing article HTML or README:** amend the current article's commit, then force-push.
  ```
  git add articles/cutlass-explained.html README.md
  git commit --amend -m "<same message>"
  git push --force-with-lease origin main
  ```
- **Publishing a new article:** one new commit.
  ```
  git add articles/cutlass-explained.html assets/articleN/
  git commit -m "Publish Part N: <article title>"
  git push origin main
  ```
- **Adding a notebook:** one new commit per notebook.
  ```
  git add notebooks/<name>.ipynb
  git commit -m "Add Part N notebook: <short description>"
  git push origin main
  ```

### GitHub Repo Structure
```
cutlass-tutorial/              ← repo root (public)
├── README.md
├── .gitignore
├── setup_colab.ipynb         # one-time setup: mount Drive, verify GPU, benchmark
├── notebooks/
│   ├── layouts_notebook.ipynb          # article 3
│   ├── thread_layouts_notebook.ipynb   # article 4
│   └── walkthrough_notebook.ipynb      # article 5
└── src/
    ├── gemm_f16_sm80.cu        # full annotated kernel (article 5)
    ├── CMakeLists.txt
    ├── verify.py               # correctness check vs. cuBLAS
    └── profile.sh              # ncu profiler invocation

Cutlass/                      ← private workspace (not in repo)
├── PLAN.md
├── REFERENCE.md
├── article1/
│   ├── article1.md
│   └── linkedin.md
├── article2/ … article5/     # drafts, outlines, linkedin posts
└── cutlass-tutorial/          # the repo lives here
```

### LinkedIn Strategy
Each article gets a LinkedIn post with:
- **Hook** (strong first line — see each article above)
- 3–5 bullet takeaways from the article
- Link to Medium article + Colab notebook
- Relevant hashtags: `#CUDA`, `#GPU`, `#MLEngineering`, `#HPC`, `#CUTLASS`, `#DeepLearning`

Post format: short punchy paragraphs, no walls of text, end with a question to drive comments.

---

## Production Schedule

| Article | Research/Draft | Review | Publish |
|---------|---------------|--------|---------|
| 1 — The Why | Week 1 | Week 1 | Week 2 |
| 2 — The Mental Model | Week 2 | Week 2 | Week 3 |
| 3 — Layouts | Week 3 | Week 3 | Week 4 |
| 4 — The Hard Part | Week 4–5 | Week 5 | Week 5–6 |
| 5 — The Payoff | Week 5–6 | Week 6 | Week 7 |

---

## Reference Materials

### CUTLASS Source & Docs
- **`REFERENCE.md`** — primary fact-checking resource for this series. Class signatures, header paths, official doc URLs, per-article API relevance, and 8 common gotchas.
- [CUTLASS 4.4.1 GitHub](https://github.com/NVIDIA/cutlass) — `include/cute/` for layout algebra, `include/cutlass/gemm/` for collective + kernel layer
- [Official docs](https://docs.nvidia.com/cutlass/latest/) — GEMM API 3.x, CuTe layouts, terminology (all URLs in `REFERENCE.md` §16)
- Key examples: `examples/00_basic_gemm/`, `examples/49_hopper_gemm_with_collective_builder/`, `examples/cute/tutorial/`

### Key Headers to Understand
| Header | Purpose |
|--------|---------|
| `cute/layout.hpp` | Core layout algebra |
| `cute/tensor.hpp` | Tensor = layout + pointer |
| `cute/atom/mma_atom.hpp` | MMA atom definitions |
| `cute/atom/copy_atom.hpp` | Copy atom definitions |
| `cutlass/gemm/collective/collective_mma.hpp` | CollectiveMma |
| `cutlass/epilogue/collective/default_epilogue.hpp` | Epilogue |
| `cutlass/gemm/device/gemm_universal_adapter.h` | Device-level launcher |

### Recommended Reading Order (CUTLASS source)
1. `cute/int_tuple.hpp` — understand `Shape` and `Stride` types
2. `cute/layout.hpp` — `Layout`, `make_layout`, `coalesce`, `composition`
3. `cute/atom/mma_atom.hpp` — `MMA_Atom`, `TiledMMA`
4. `examples/00_basic_gemm/` — simplest end-to-end example
5. `examples/cute/tutorial/` — step-by-step cute tutorial

### Papers / Background
- *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking* (Jia et al.) — memory hierarchy numbers
- *CUTLASS: Fast Linear Algebra in CUDA C++* (Kerr et al., GTC 2017) — original design rationale
- NVIDIA Hopper Architecture Whitepaper — TMA, warp-specialized pipelines

---

## Success Metrics

- **Engagement:** >500 claps per article on Medium; >2,000 impressions per LinkedIn post
- **Notebook usage:** >100 Colab notebook opens per article
- **GitHub:** >50 stars on the series repo after full publication
- **Follow-through:** All 5 articles published within 7 weeks

---

*Last updated: March 14, 2026*

---

## Progress Tracker

| # | Title | Status | Draft Started | Draft Done | Published | Medium Link | LinkedIn Post |
|---|-------|--------|:-------------:|:----------:|:---------:|-------------|---------------|
| 1 | The Why — *CUTLASS — Between cuBLAS and Raw CUDA* | 🟡 In review | Mar 14 | Mar 14 | — | — | Draft ready (`article1/linkedin.md`) |
| 2 | The Mental Model — *The mental model that makes CUTLASS click* | ⬜ Not started | — | — | — | — | — |
| 3 | Layouts — *CUTLASS layouts — from tensor algebra to GPU memory* | ⬜ Not started | — | — | — | — | — |
| 4 | The Hard Part — *Thread value layouts and compositions* | ⬜ Not started | — | — | — | — | — |
| 5 | The Payoff — *Writing your first CUTLASS kernel — complete walkthrough* | ⬜ Not started | — | — | — | — | — |
| B | Bonus — *We built a CUTLASS kernel. Then I pointed an AI agent at it.* | ⬜ Not started (after Part 5) | — | — | — | — | — |

### Status Key
| Symbol | Meaning |
|--------|---------|
| ⬜ | Not started |
| 🔵 | In progress |
| 🟡 | In review — notes.md TODOs being resolved |
| ✅ | Published on Medium — all TODOs done, proofread, deep refinement complete |
| 📣 | LinkedIn post published (tracked separately) |

### Notebook Tracker
| Article | Notebook | Colab Link | Last Tested |
|---------|----------|------------|-------------|
| 3 | `layouts_notebook.ipynb` | *(live when repo is public)* | — |
| 4 | `thread_layouts_notebook.ipynb` | *(live when repo is public)* | — |
| 5 | `walkthrough_notebook.ipynb` | *(live when repo is public)* | — |

### GitHub
- **Repo:** `Nitin-x2a/cutlass-tutorial` — private, local + remote in sync
- **Commits:** Initial commit + one per notebook (3 notebook stubs committed)
- **Strategy:** amend for edits, new commit per notebook added; make public before Article 1 goes live
- **Colab badges:** HTML `<a target="_blank">` — live in README, functional once repo is public
