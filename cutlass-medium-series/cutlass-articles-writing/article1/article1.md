# CUTLASS � Between cuBLAS and Raw CUDA

---

When you need matrix multiply on a GPU, your options sit on a spectrum. At one end: a high-level library like **cuBLAS** � fast, battle-tested, fixed API. You call it, it runs, you can't see inside. At the other end: a hand-written **CUDA kernel** � full control, every optimization your responsibility, every line of index arithmetic written by you. In between sits **CUTLASS**: a framework that lets you compose a high-performance kernel from typed building blocks, with the compiler doing the heavy lifting.

This article explains why that middle ground exists and what CUTLASS actually is. By the end you'll understand:

- Why matrix multiply is hard to write well on a GPU, and where the performance gap comes from
- Where CUTLASS sits relative to cuBLAS and raw CUDA, and when to reach for it
- How CUTLASS maps onto GPU memory levels � the model that makes each abstraction click

---

## What's a GEMM?

GEMM stands for **GE**neral **M**atrix **M**ultiply:

$$C = \alpha \cdot A \times B + \beta \cdot C$$

A is M � K, B is K � N, C is M � N. Each output element of C is the dot product of one row of A with one column of B � K multiply-adds. The animation makes it concrete:

*(insert matmul.gif here)*

Total work: 2�M�N�K floating-point operations � K multiply-adds per output element, M�N elements total, two ops each � the number behind every TFLOP/s figure you'll see. For this series: a=1, �=0 � just C = A � B.

---

## Why GEMM is everywhere

Matrix multiply has a dedicated name because every major numerical library � BLAS, cuBLAS, MKL � organizes around it as the fundamental primitive. Look closely and **most of deep learning is GEMM in disguise**:

- A fully-connected layer? GEMM (activations � weights).
- A convolutional layer? Typically lowered to GEMM via `im2col`.
- Attention in a transformer? Three GEMMs for Q, K, V projections, two more for the attention scores.

If you optimize GEMM, you have optimized a massive fraction of modern ML inference and training. This is why NVIDIA has entire teams dedicated to it � and why CUTLASS exists.

---

## The naive kernel leaves 99% of hardware idle

The simplest GPU implementation assigns one thread to each output element. On a GPU, threads are grouped into blocks � `blockIdx` identifies which block a thread belongs to, `threadIdx` its position within that block. Together they map every thread to one `(row, col)` of C:

```cpp
__global__ void naive_gemm(const float* A, const float* B, float* C,
                            int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
```

It works. Parallel � all M�N threads running simultaneously across the GPU's cores. Here is what it benchmarks on a T4 (Colab free tier) for M=N=K=4096:

*Peak* is the maximum TFLOP/s the hardware can theoretically deliver � perfect pipelining, no memory stalls. A T4 does about 8 TFLOP/s of FP32. Kernels are measured as a fraction of that ceiling.

| Implementation | Time | TFLOP/s | % of Peak |
|---|---|---|---|
| Naive CUDA kernel | 1500 ms | 0.09 | 1% |
| cuBLAS | 20 ms | 7 | 70% |

*T4 (SM75), M=N=K=4096, FP32 SGEMM. Approximate � run the setup notebook for your exact numbers.*

The naive kernel is **75� slower** than cuBLAS and claims under 1% of peak. Something is very wrong.

*(cuBLAS is NVIDIA's hand-optimized matrix library � the production baseline. T4 is the GPU available on Colab's free tier, used here as the benchmark target throughout this series.)*

*Want to run this and see your GPU's numbers? The setup notebook runs both kernels and prints TFLOP/s � link at the end of this part.*

---

## Why it is slow: threads don't share

For M=N=K=4096 there are M�N = 16,777,216 threads � one per output element. Each thread works independently:

1. Load its row of A from global memory � K floats
2. Load its column of B from global memory � K floats
3. Accumulate the dot product � K multiply-adds
4. Write one result to C

*(insert naive.gif here)*

*(The animation steps through threads one at a time for clarity � in reality all M�N threads fire simultaneously.)*

**The problem: shared data, no shared loads.** Thread (0,0) and Thread (0,1) both need row 0 of A � each fetches it independently from global memory. Row 0 gets loaded N = 4096 times. Every row of A is loaded N times. Every column of B is loaded M times.

**Total global memory traffic** � measured in bytes moved, not bytes stored:

$$\text{Data moved} = M \cdot N \cdot 2K \cdot 4\ \text{bytes} \approx 549\ \text{GB}$$

Compare that to the actual data:

| | Size | Time at T4 bandwidth |
|---|---|---|
| A + B + C (total data) | 192 MB | 0.6 ms |
| Naive kernel actually fetches | 549 GB | 1500 ms |

2800� more data than the problem requires.

**Why caches don't rescue it.** T4 has L1 (32 KB per SM) and L2 (4 MB). A alone is 64 MB � it evicts before any reuse lands. Within a single warp, hardware can broadcast one VRAM address to all 32 threads requesting it simultaneously. But threads across warps re-fetch independently. The 549 GB figure holds in practice.

That redundancy is the whole problem. The fix � **tiling** � loads each value once into fast on-chip shared memory and lets every thread in a block reuse it.

---

## The memory hierarchy

GPU memory is layered. Every level trades size for speed:

| Level | Bandwidth | Capacity | Managed by |
|---|---|---|---|
| HBM (global memory) | 2 TB/s | 16�80 GB | Driver / runtime |
| L2 cache | 12 TB/s | 4�50 MB | Hardware (automatic) |
| Shared memory | 19 TB/s | 48�228 KB per SM | Programmer (explicit) |
| Registers | 220 TB/s | 256 KB per SM | Compiler |

*Bandwidth figures are approximate, based on A100 (SM80). T4 and other GPUs have lower absolute bandwidth at each tier � the relative ordering holds.*

Each step down is roughly 10� smaller but 10� faster. **The naive kernel touches only HBM.** That is the root cause of the 2800� data waste above.

Tiling climbs this hierarchy � loading a block of A and B into shared memory once, letting all threads in that block reuse it, then moving to the next block. Everything in this series is about doing that efficiently.

CUTLASS's template hierarchy maps directly onto memory levels � each abstraction owns one tier.

The class names below will look unfamiliar � that's expected. Think of this as a map, not a glossary. Each row is one article.

| CUTLASS abstraction | Memory level | Introduced in |
|---|---|---|
| `GemmUniversal` | Whole problem / HBM | Part 1 (this one) |
| `CollectiveMma` + `TiledCopy` | CTA tile / Shared memory | Part 2 |
| `cute` Layout + `Swizzle` | Layout within shared memory | Part 3 |
| `TiledMma` / `MmaAtom` | Warp tile / Registers | Part 4 |
| Pipeline stages | Latency hiding across levels | Part 5 |

This series is that table, expanded into five articles.

---

## Tiling in raw CUDA: it works, but at a cost

The GPU has a small, fast, on-chip scratchpad called **shared memory** � roughly 48�164 KB per **thread block** (a group of up to 1024 threads that run together on the same SM and share data). Tiling uses it: instead of each thread independently fetching from VRAM, the whole block cooperates � load a tile of A and a tile of B into shared memory once, let every thread reuse it, then advance to the next tile.

**Why tiling cuts bandwidth.** With a tile of size T, each float in A is loaded N/T times instead of N � a T� reduction in memory traffic:

| Tile size T | Data moved | Notes |
|---|---|---|
| 1 (naive) | 549 GB | Every float fetched N times |
| 32 | 17 GB | Common starting point |
| 128 | 4 GB | cuBLAS / CUTLASS range |
| 8 (ideal) | 192 MB | Each float loaded exactly once |

Partial sums accumulate in **registers** � each thread owns a `float acc` that persists across K-tile steps. Only the final result is written back to VRAM.

**A note on the diagrams.** Both GIFs use the same two-row layout: the top shows the *logical* view � matrices as 2D grids as you'd write on paper. The VRAM row below shows how those same values sit in memory.

Two layouts appear in the diagrams:

- **Row-major** (A and C): elements in the same row are adjacent in memory. Stride equals one row width.
- **Column-major** (B): elements in the same *column* are adjacent. This ensures B's column vectors � which each thread reads in full � are contiguous in memory, enabling a single coalesced load.

CUTLASS makes this explicit in the type declaration: `cutlass::layout::RowMajor` and `cutlass::layout::ColumnMajor`.

*(insert tiled.gif here)*

The full listing runs about 120 lines. Every line falls into one of five steps:

```
Load tile of A into shared memory
Load tile of B into shared memory
__syncthreads()              ? wait for all loads before computing
Accumulate dot product from shared memory
__syncthreads()              ? done with this tile before overwriting it
Advance to next tile, repeat
```

Three things make the real implementation harder than this sketch:

- **Boundary guards** � tile sizes rarely divide M, N, K evenly. Every load needs an in-bounds check.
- **Vectorized loads** � to saturate memory bandwidth, loads should be 128-bit (`float4`) rather than one float at a time.
- **Bank conflict padding** � shared memory has 32 banks. Load the wrong stride and all 32 threads in a warp serialize. Adding one padding column (`+1` to the row width) eliminates it.

I spent three days writing that version: shared memory tiles, cooperative loads, manual double buffering. Day one: get the tiling logic right. Day two: fix the bank conflicts. Day three: six hours chasing a `__syncthreads()` in the wrong place that produced silently wrong output on certain matrix sizes and correct output on others.

It worked. About 120 lines of dense index arithmetic. Nobody wanted to read it � including me, six weeks later. At production scale, that story gets worse.

---

## What CUTLASS is

CUTLASS is not a black-box library with a runtime API. It's a **framework of composable C++ templates**.

You declare what you want � element types, tile sizes, memory layouts, compute instructions � and CUTLASS generates an optimized kernel at compile time. It sits in the space between cuBLAS (black box, high performance, fixed API) and raw CUDA (full control, everything manual).

Reach for CUTLASS over cuBLAS when you need:

- A custom epilogue � GEMM + activation + bias fused in one kernel.
- A non-standard data type.
- A tile shape tuned to a specific problem size.
- Visibility into what the kernel is doing, not just the result.

**Why does CUTLASS look like this?** CUTLASS uses C++ template metaprogramming. When you write `using CollectiveMainloop = ...`, you are not calling a function � you are declaring a *type*. The compiler instantiates the full kernel from that type at compile time. No runtime dispatch. No virtual functions. No configuration parsed at launch. Changing a tile size means recompiling � and in exchange you get a fully unrolled, specialized kernel with zero host overhead.

The class names (`CollectiveMma`, `TiledMma`, `MmaAtom`) will feel opaque right now. Each one maps to a level in the memory hierarchy you just saw � and each gets its own article. The name labels something you'll understand concretely before you encounter it.

Here is the full declaration we're working toward � four `using` statements, one per abstraction layer:

```cpp
// Step 1 � what the inner loop does: which hardware, types, tile shape.
//           This is where "tiling strategy" becomes a compile-time type.
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm80, cutlass::arch::OpClassTensorOp,
    cutlass::half_t, cutlass::layout::RowMajor,    8,   // A: FP16, row-major
    cutlass::half_t, cutlass::layout::ColumnMajor, 8,   // B: FP16, col-major
    float,                                              // accumulator: FP32
    cute::Shape<_128,_128,_32>, cute::Shape<_1,_1,_1>,  // CTA tile: 128�128�32
    cutlass::gemm::collective::StageCountAuto,          // compiler picks pipeline depth
    cutlass::gemm::collective::KernelScheduleAuto       // compiler picks best schedule
>::CollectiveOp;

// Step 2 � what happens after the inner loop: scale, bias, write output.
using CollectiveEpilogue = cutlass::epilogue::collective::DefaultEpilogue<
    cutlass::half_t,
    cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
    cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
    cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 1, float, float>>;

// Step 3 � combine into a stateless kernel type (pure structure, no data).
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int,int,int,int>,   // problem shape [M,N,K,L]
    CollectiveMainloop,
    CollectiveEpilogue>;

// Step 4 � wrap in a device adapter that holds arguments and launches the grid.
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

Four layers: mainloop, epilogue, kernel, adapter. Each parameter slots into one of them. Most are opaque right now � that's what the next four articles are for.

---

## Before you follow along with the code

Parts 3�5 each have a Colab notebook. Run the setup notebook before any of them � it verifies your GPU, fetches the CUTLASS headers, and runs the naive kernel from this part so you can see your own numbers.

**[? Run the setup notebook](https://colab.research.google.com/github/Nitin-x2a/cutlass-tutorial/blob/main/setup_colab.ipynb)**
All code and notebooks for this series: **[github.com/Nitin-x2a/cutlass-tutorial](https://github.com/Nitin-x2a/cutlass-tutorial)**
---

## What's next

Each part adds one layer of understanding. By the end of Part 5 every parameter in the 4-step declaration above will be readable � not just recognizable.

- **Part 2 � The mental model:** How `CollectiveMma` turns the tiling loop into a composable type � and why each CUTLASS class owns exactly one level of the memory hierarchy you just saw.
- **Part 3 � Layouts:** How `cute::Layout` maps tensor coordinates to memory addresses with no guesswork. This is the foundation that makes every other CUTLASS abstraction precise rather than approximate.
- **Part 4 � Thread value layouts:** How `TiledMma` and `MmaAtom` specify which of the 32 threads in a warp owns which output value � the step that turns a tile into a concrete register assignment.
- **Part 5 � The full kernel:** Mainloop, epilogue, and pipeline assembled. `CollectiveBuilder` to kernel launch � every parameter in the declaration from Part 1, explained.

---

*Next: Part 2 � The mental model that makes CUTLASS click (coming soon)*

---

**Tags:** CUTLASS, CUDA, GPU Programming, GEMM, HPC, Machine Learning, Deep Learning
