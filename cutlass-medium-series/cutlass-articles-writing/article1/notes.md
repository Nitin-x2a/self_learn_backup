# Article 1 — Notes & TODO

## Publish Checklist
- [x] Benchmark numbers verified — from NVIDIA published benchmarks (REFERENCE.md §1); footnote added to table
- [x] "% of Peak" column confirmed — FP16 TensorCore peak ~125 TFLOP/s; footnote added
- [ ] Setup notebook Colab link filled in
- [ ] Article 2 link at bottom filled in (placeholder: "coming soon" — update when Part 2 publishes)
- [ ] Repo made public
- [ ] LinkedIn post (`linkedin.md`) ready to go
- [ ] Medium draft uploaded, tags set, canonical URL set
- [ ] Progress Tracker in PLAN.md updated to 🚀

---

## Ideas / Improvements
- [ ] Replace the ASCII matmul diagram with an animated GIF that clearly shows how C[i,j] is built up as the dot product sweeps across row i of A and column j of B

## Benchmarks to verify
- [ ] Run setup_colab.ipynb Step 3 on an A100 and replace placeholder numbers in the table (currently ~180 ms / ~0.76 TFLOP/s naive, ~1.4 ms / ~97 TFLOP/s cuBLAS)
- [ ] Confirm which A100 peak to use for "% of Peak" column — or drop the column until numbers are verified

## Links to fill in
- [ ] Setup notebook Colab link (currently placeholder)
