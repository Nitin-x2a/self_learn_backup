# Article 3 — Layouts

**Title:** *"CUTLASS layouts — from tensor algebra to GPU memory"*
**Status:** Not started
**Notebook:** `layouts_notebook.ipynb`

## What this article does
Makes `cute` layouts concrete: Shape, Stride, how logical coordinates map to physical offsets, and how Swizzle eliminates bank conflicts as a type parameter rather than a guesswork hack.

## Hook
> "The moment CUTLASS layouts clicked for me: a Layout isn’t just a way to index memory. It’s a way to guarantee that correct indexing is also fast indexing."

## GPU context (brief — 1 paragraph)
Shared memory has 32 banks. Threads in a warp hitting the same bank serialize. The access pattern — determined by layout — is what causes this.

## Raw CUDA role (contrast only)
"`+1` padding hack and `reinterpret_cast<float4*>`. Works, but it’s guesswork. In CUTLASS: declare the layout."
2 lines only. Do not explain how the padding hack works in detail.

## Structure
1. **Hook:** "The moment layouts clicked..."
2. **What a Layout is:** `(Shape, Stride)`, coord→offset with concrete 4×8 example. Introduce static integers (`_4`, `Int<4>{}`) vs dynamic (`int n`) — the reader will see both everywhere.
3. **Why layout determines performance:** bank conflicts, 32 banks, serialization
4. **Swizzle:** `Swizzle<B,M,S>` — B bits XOR'd, M mask bits, S shift. Before/after bank conflict comparison; no index math to write — declare the type, CUTLASS handles it.
5. **Vectorized loads fall out of the layout:** 128-bit loads, no `reinterpret_cast`
6. **Raw CUDA contrast:** 2 lines
7. **End:** "Layouts describe memory. Article 4 is about registers — and which thread owns which piece of the output."

## Notebook: `layouts_notebook.ipynb`
- coord→offset table for row-major, col-major, swizzled layouts
- Bank map: which bank does each warp thread hit?
- Before/after swizzle: bank conflict metric
- Use `cute::print_layout(L)` (host-side) for ASCII tables; `cute::print_latex(L)` for color-coded PDF output

## LinkedIn Hook
> "The moment CUTLASS layouts clicked for me: a Layout isn’t just a way to index memory. It’s a way to guarantee that correct indexing is also fast indexing."
## Reference
- `REFERENCE.md` §5 (CuTe Layout), §6 (CuTe Tensor), §9 (Swizzle)
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html