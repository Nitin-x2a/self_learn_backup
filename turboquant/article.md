# Squeezing LLM Memory: From the KV-Cache to TurboQuant

*A technical deep-dive from first principles — LLM architecture, GPU memory, digital numbers, and the three tricks that make TurboQuant tick.*

---

<!-- NOTEBOOK LINK: turboquant_intuition.ipynb — run all cells before reading -->

---

## 0. Hook

<!-- TODO: ~200 words -->
<!-- Open with the long-context memory wall. State TurboQuant's claim. Tell reader what they'll learn. -->

---

## 1. What are Q, K, V — and Why Does the Cache Exist?

<!-- TODO: ~500 words -->
<!-- Cover: attention formula, per-token K/V, why we cache, concrete memory numbers at scale -->
<!-- CODE: notebook cell 2 (Step 0) — the raw key vector is exactly what gets cached -->

---

## 2. Why GPU Memory Architecture Amplifies the Problem

<!-- TODO: ~400 words -->
<!-- Cover: HBM, bandwidth vs capacity, roofline model in one line, quantization = bandwidth fix -->

---

## 3. How Numbers are Stored Digitally — and What Quantization Actually Does

<!-- TODO: ~500 words -->
<!-- Cover: float32 (sign/exponent/mantissa), INT8, the quantization operation, scale overhead -->
<!-- CODE: notebook cells 4–6 (Steps 1–2) -->

---

## 4. Why Uniform Quantization Wastes Bits

<!-- TODO: ~300 words -->
<!-- Cover: Gaussian histogram, uniform bins in the tails, motivation for adaptive quantizers -->
<!-- CODE: notebook cell 4, Step 1 error histograms -->

---

## 5. TurboQuant Trick 1 — Random Rotation

<!-- TODO: ~400 words -->
<!-- Cover: per-block scale problem, JL lemma, σ = ‖k‖/√D, dot-product invariance, overhead table -->
<!-- CODE: notebook cell 8 (Step 3) -->

---

## 6. TurboQuant Trick 2 — Lloyd-Max Optimal Quantizer

<!-- TODO: ~400 words -->
<!-- Cover: Lloyd-Max algorithm, 2.6× MSE improvement, zero extra bits, boundaries/levels table -->
<!-- CODE: notebook cells 10–11 (Step 4) -->

---

## 7. TurboQuant Trick 3 — QJL Residual Correction

<!-- TODO: ~500 words -->
<!-- Cover: residual bias, QJL estimator formula, sign bits, π/2 factor, cost +1 bit/val, bit budget -->
<!-- CODE: notebook cell 12 (Step 5) -->

---

## 8. Putting It All Together

<!-- TODO: ~400 words -->
<!-- Cover: full method table, composability of tricks, inference integration, paper results -->
<!-- CODE: notebook cells 14 + Appendix D (Steps 6 + D=128) -->

---

## 9. Conclusion

<!-- TODO: ~200 words -->
<!-- TurboQuant in three lines, open questions, links to paper + GitHub -->

```
k_rot  = k  @ R.T               # rotate  → one σ describes everything
k_lm   = LloydMax(k_rot, σ)     # quantize optimally for N(0,σ²) → 2.6× less MSE
dot_tq = q_rot·k_lm + QJL(ε)   # correct dot-product bias with 1-bit signs
```

**References**
- [TurboQuant — arXiv 2503.05443](https://arxiv.org/abs/2503.05443)
- [Google Research blog](https://research.google/blog/turboquant-lossless-kv-cache-quantization-for-llm-inference/)
- [Companion notebook — GitHub](#)  <!-- update link after push -->
