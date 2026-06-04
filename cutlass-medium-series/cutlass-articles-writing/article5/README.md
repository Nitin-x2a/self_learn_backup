# Article 5 — The Payoff

**Title:** *"Writing your first CUTLASS kernel — complete walkthrough"*
**Status:** Not started
**Notebook:** `walkthrough_notebook.ipynb`

## What this article does
Four articles of mental model. This one writes the kernel. Every concept from Articles 1–4 shows up in the final code — labelled, cross-referenced, and for the first time fully readable.

## Hook
> "Four articles of building the mental model. This one is where we write the kernel. Everything from Articles 1–4 clicks into place — and for the first time, the template declaration from Article 1 is completely readable."

## Structure
1. **Hook:** "Four articles of mental model. This one is where we write the kernel."
2. **Assemble using the 4-step pattern from Article 1** (each step labelled with where it was explained):
   - **Step 1** `CollectiveBuilder` → `CollectiveOp` — tile shape, types, pipeline (Articles 1–3)
   - Then open the builder output: show equivalent expert-mode `CollectiveMma` — every parameter now readable (Articles 2–4)
   - **Step 2** `DefaultEpilogue` with `LinearCombination` — αA×B + βC
   - **Step 3** `GemmUniversal<Shape, Mainloop, Epilogue>` — stateless kernel (ties mainloop + epilogue)
   - **Step 4** `GemmUniversalAdapter<GemmKernel>` — stateful host handle; maps Arguments → Params, launches grid
3. **Full annotated kernel:** every line traceable back to the article that introduced it
4. **Colab notebook:** build → launch → correctness vs. cuBLAS → TFLOP/s measurement → profiler walkthrough. Primary target SM80 (A100 Colab session). Includes SM75 (T4, free-tier) fallback variant with inline notes on differences.
5. **Where next:** Hopper (TMA, warp-specialized pipelines), custom epilogues, fused kernels. One paragraph, signposts only.

## Source Files
```
article5/
├── gemm_f16_sm80.cu          # full annotated kernel
├── CMakeLists.txt
├── verify.py                  # correctness check vs. cuBLAS
├── profile.sh                 # ncu invocation
└── walkthrough_notebook.ipynb
```

## LinkedIn Hook
> "Four articles of building mental model. This one is where we write the kernel. Everything from Articles 1–4 clicks into place — and for the first time, the template declaration from Article 1 is completely readable."

## Reference
- `REFERENCE.md` §3 (Canonical Assembly Pattern) — the 4-step pattern this article implements
- `REFERENCE.md` §4 (Dispatch Policies), §10 (Async Pipeline), §11–13 (GemmUniversal, Adapter, Epilogue)
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html
- Example to study: `examples/49_hopper_gemm_with_collective_builder/` (same pattern, Hopper target)
