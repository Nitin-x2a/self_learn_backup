# CUTLASS Tutorial

*A depth-first guide to CUTLASS for GPU engineers — from first principles to a production kernel*

A series of articles building a complete mental model of CUTLASS from first principles — what it is, how it maps onto GPU hardware, and how to use it to write kernels that are both fast and maintainable.

**Target audience:** ML engineers, CUDA developers, and HPC practitioners with GPU programming basics  
**CUTLASS version:** 4.4.1 (February 2026) — covers the 3.x C++ API  
**Target GPU:** A100 / SM80 (FP16 inputs, FP32 accumulation); notebook fallback for T4 / SM75

---

## Articles

| # | Title | Medium |
|---|-------|--------|
| 1 | *CUTLASS — Between cuBLAS and Raw CUDA* | *(coming soon)* |
| 2 | *The Mental Model That Makes CUTLASS Click* | — |
| 3 | *Layouts — From Tensor Algebra to GPU Memory* | — |
| 4 | *Thread Value Layouts — Where Most Engineers Get Stuck* | — |
| 5 | *The Full Kernel — Complete Walkthrough* | — |

*Articles 2–5 publish as the series progresses.*

---

## Setup

Run this once before any article notebook — it verifies your GPU, fetches CUTLASS headers, and runs the naive GEMM benchmark from Article 1:

<a href="https://colab.research.google.com/github/Nitin-x2a/cutlass-tutorial/blob/main/setup_colab.ipynb" target="_blank"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>  
**[`setup_colab.ipynb`](setup_colab.ipynb)**

## Notebooks

Notebooks accompany Articles 3–5. They will be linked here as each article publishes.

| Article | Notebook |
|---------|----------|
| 3 — Layouts | [`notebooks/layouts_notebook.ipynb`](notebooks/layouts_notebook.ipynb) |
| 4 — Thread Value Layouts | [`notebooks/thread_layouts_notebook.ipynb`](notebooks/thread_layouts_notebook.ipynb) |
| 5 — The Full Kernel | [`notebooks/walkthrough_notebook.ipynb`](notebooks/walkthrough_notebook.ipynb) |

---

## Requirements

| Requirement | Version |
|-------------|---------|
| CUDA | 11.4+ (12.8 recommended) |
| C++ standard | C++17 |
| CUTLASS | 4.4.1 (header-only; cloned by setup notebook) |
| Python | 3.8+ |
| PyTorch | 2.0+ (for notebooks) |
| GPU | T4 / SM75 minimum; A100 / SM80 for full benchmarks |

---

## Repo structure

```
cutlass-tutorial/
├── README.md
├── setup_colab.ipynb         ← start here
├── notebooks/
│   ├── layouts_notebook.ipynb          ← article 3
│   ├── thread_layouts_notebook.ipynb   ← article 4
│   └── walkthrough_notebook.ipynb      ← article 5
├── src/
│   ├── gemm_f16_sm80.cu        ← full annotated kernel (article 5)
│   ├── CMakeLists.txt
│   ├── verify.py               ← correctness check vs. cuBLAS
│   └── profile.sh              ← ncu profiler invocation
├── articles/
│   └── cutlass-explained.html  ← web-ready export for each article
└── assets/
    └── article1/               ← GIFs and formula images (hotlinked by articles)
```
