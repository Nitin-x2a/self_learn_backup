# Article 2 — The Mental Model

**Title:** *"The mental model that makes CUTLASS click"*
**Status:** Not started

## What this article does
Gives the reader the map that makes the entire CUTLASS API feel non-arbitrary: GPU memory is a hierarchy, tiling is the strategy for climbing it, and every class in CUTLASS lives at exactly one level of that hierarchy.

## Hook
> "CUTLASS confused me until I stopped reading the code and started drawing the memory hierarchy. Every class in CUTLASS is one row in that diagram."

## GPU context (brief)
HBM → L2 → shared memory → registers. Each level: bandwidth, latency, capacity, who manages it. One table, one ASCII diagram. Keep to 2 paragraphs max.

## Raw CUDA role (contrast only)
"This is ~120 lines in raw CUDA. In CUTLASS it's a type declaration."
Line counts only. Do not walk through the raw CUDA implementation.

## Structure
1. **Hook:** "CUTLASS confused me until I stopped reading the code..."
2. **The hierarchy:** table + ASCII diagram, 2 paragraphs
3. **Tiling as strategy:** data reuse math, show the arithmetic
4. **CUTLASS as the hierarchy made explicit:** class → level mapping table
5. **`CollectiveMma` + `TiledCopy` via the builder:** introduce through `CollectiveBuilder` — map each argument to the hierarchy level it controls (arch tag, tile shape, element type, copy strategy). Avoid the full 15-parameter expert `CollectiveMma` signature here — that belongs in Article 5 once the reader has all the pieces.
6. **Raw CUDA contrast:** line counts only
7. **End:** "The map is in your head. Article 3 is where it gets algebraic."

## Visualization tools
- ASCII table: memory hierarchy (HBM → L2 → smem → registers) with BW + latency numbers
- ASCII table: CUTLASS class → memory level mapping
- `cute::print_latex(tiled_copy)` — generates color-coded thread/value layout diagram (preview; Article 4 goes deep)

## Reference
- `REFERENCE.md` §2 (API Hierarchy), §3 (Assembly Pattern), §14 (CollectiveBuilder)
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html

## LinkedIn Hook
> "CUTLASS confused me until I stopped reading the code and started drawing the memory hierarchy. Every class in CUTLASS is one row in that diagram."

## Publish checklist
- [ ] Update Part 1 footer: replace "coming soon" with live Medium link for this part
