# TurboQuant — From KV-Cache to 4-bit Attention

Companion code for the Medium article: *(link coming)*

Walks from first principles — LLM architecture, GPU memory, digital number representation, and the three tricks that make TurboQuant tick — all the way to a working implementation in pure NumPy.

## Notebooks

| Notebook | Description |
|----------|-------------|
| [`turboquant_intuition.ipynb`](turboquant_intuition.ipynb) | **Start here.** Step-by-step walkthrough on a D=10 toy vector + D=128 scale-up. No charts, pure print output. Each cell mirrors one concept in the article. |
| [`turboquant_clean.ipynb`](turboquant_clean.ipynb) | Full visual notebook with `Plots` class. 27 cells, compute/plot fully decoupled. Requires matplotlib. |

## Quick Start

```bash
pip install numpy matplotlib ipykernel
jupyter notebook turboquant_intuition.ipynb
```

Run cells top-to-bottom. Each section builds on variables defined in earlier cells.

## Files

| File | Description |
|------|-------------|
| `turboquant_demo.py` | Standalone script, paper-accurate comparison (no notebook required) |
| `article.md` | Article source — Markdown |
| `article.html` | Medium-ready HTML (generated from article.md) |
| `PLAN.md` | Article outline, writing checklist, workflow instructions |

## What TurboQuant Does in Three Lines

```python
k_rot  = k  @ R.T               # rotate → one σ describes everything  (JL lemma)
k_lm   = LloydMax(k_rot, σ)     # quantize optimally for N(0,σ²)       (2.6× less MSE)
dot_tq = q_rot @ k_lm + QJL(ε) # correct dot-product bias              (+1 bit/val)
```

**Result:** ~4.25 bits/val vs Block-INT4's 8 bits/val, quality-neutral on attention routing.

## References

- [TurboQuant — arXiv 2503.05443](https://arxiv.org/abs/2503.05443)
- [Google Research blog](https://research.google/blog/turboquant-lossless-kv-cache-quantization-for-llm-inference/)
