# Article 4 — The Hard Part

**Title:** *"Thread value layouts and compositions — where most engineers struggle"*
**Status:** Not started
**Notebook:** `thread_layouts_notebook.ipynb`

## What this article does
Thread value layouts are the thing every CUTLASS tutorial glosses over. This is the honest version: `MmaAtom`, `TiledMma`, `partition_C` explained without hand-waving — including the common mistakes and how to debug them.

## Hook
> "Every CUTLASS tutorial I found glossed over thread value layouts. Probably because they’re genuinely hard. Here’s the honest version — the part where most engineers get stuck."

## GPU context (brief — 2 paragraphs)
Warp = 32 threads in lockstep. `mma.sync` = one instruction, entire warp computes a 16×8×16 matmul. ~8× throughput vs FP32 FMAs. The hardware defines which thread holds which output element — `MmaAtom` makes that mapping explicit rather than implicit.

## Raw CUDA role (contrast only)
"`wmma` exists for this. It works. But the fragment layout is implicit — you trust the hardware mapping is correct. In CUTLASS the layout is a type you can inspect." One paragraph, no code.

## Structure
1. **Hook:** "Every CUTLASS tutorial glossed over this..."
2. **Tensor Cores briefly:** `mma.sync`, 16×8×16, ~8× throughput
3. **`Mma_Atom`:** decode `SM80_16x8x16_F16F16F16F16_TN` step by step — name encodes SM target, M×N×K tile, input/output types, and transpose flags
4. **Visualize:** which thread owns which output element in a 16×8 tile (notebook)
5. **`TiledMma`:** tile the atom, explain the resulting tile shape
6. **`partition_C`:** concrete walk-through with actual coordinates
7. **Common mistake and fix:** mismatched tile shapes, compile error, fix
8. **Raw CUDA contrast:** one paragraph, no code
9. **End:** "You have the full mental model. Article 5 is where it becomes a running kernel."

## Notebook: `thread_layouts_notebook.ipynb`
- SM80 `Mma_Atom` thread/value layout visualization (`SM80_16x8x16_F16F16F16F16_TN`)
- Given thread ID + value index → output matrix coordinate
- Use `cute::print_latex(tiled_mma)` to generate the color-coded thread ownership diagram
- Common mistake: tile shape mismatch → compile error + fix

## LinkedIn Hook
> "Every CUTLASS tutorial I found glossed over thread value layouts. Probably because they’re genuinely hard. Here’s the honest version — the part where most engineers get stuck."
## Reference
- `REFERENCE.md` §7 (Atom), §8 (TiledMma / TiledCopy)
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html (Tiled MMA and Copy section)