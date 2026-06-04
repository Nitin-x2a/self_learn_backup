# CUTLASS Reference — Shared Across All Articles

> This file is a private working reference, not published. It compiles the key
> API facts, concept definitions, and code patterns needed to write and fact-check
> all five articles in the series. Sources: official NVIDIA CUTLASS 4.4.1 docs
> (https://docs.nvidia.com/cutlass/latest/) fetched March 2026.

---

## 0. Version & Hardware

| Item | Value |
|------|-------|
| Latest release | **CUTLASS 4.4.1** (February 2026) |
| Minimum CUDA | 11.4 |
| Recommended CUDA | 12.8 |
| C++ standard | C++17 |
| New in 4.x | **CuTe DSL** — Python-native interface (same core concepts, no C++ required) |
| Series focus | CUTLASS 3.x C++ API (fully valid and unchanged in 4.x) |

### Supported GPU Architectures

| Architecture | SM | Example GPU |
|--------------|----|-------------|
| Volta | sm_70 | V100 |
| Turing | sm_75 | RTX 2080 |
| Ampere | sm_80 / sm_86 | A100, A10 (series target) |
| Ada | sm_89 | RTX 4090 |
| Hopper | sm_90 | H100 |
| Blackwell | sm_100 / sm_120 | B200 |

**Series benchmark GPU:** A100 (SM 80), FP16 inputs, FP32 accumulation.

---

## 1. Performance Reference (Article 1 anchor)

| Implementation | TFLOP/s | % A100 Peak |
|----------------|---------|-------------|
| Naive CUDA (global memory only) | ~0.76 | ~0.6% |
| Tiled shared memory CUDA | ~10–12 | ~8–10% |
| cuBLAS | ~97 | ~77% |
| CUTLASS (well-tuned) | ~85–95 | ~67–75% |

A100 FP16 peak: ~125 TFLOP/s (TensorCore).

---

## 2. API Hierarchy — The Mental Model

CUTLASS organises GEMM into five layers, highest to lowest:

```
Device     →  cutlass::gemm::device::GemmUniversalAdapter
Kernel     →  cutlass::gemm::kernel::GemmUniversal
Collective →  cutlass::gemm::collective::CollectiveMma
              cutlass::epilogue::collective::DefaultEpilogue / Epilogue
Tiled      →  cute::TiledMma  /  cute::TiledCopy
Atom       →  cute::Mma_Atom  /  cute::Copy_Atom
```

The pseudocode loop structure maps directly to this:

```cpp
// Device/Kernel layer — implicit CUDA grid launch
for (cluster_m ...) {
  for (cluster_n ...) {

    // Collective layer — CollectiveMma, iterates k-tiles
    for (int k_tile = 0; k_tile < K_tiles; ++k_tile) {

      // Tiled layer — TiledMma loops, fully unrolled
      for (tiled_mma_k ...)
        for (tiled_mma_m ...)
          for (tiled_mma_n ...)
            mma.call(d, a, b, c);  // Atom layer
    }
  }
}
```

---

## 3. Canonical Assembly Pattern (CUTLASS 3.x "Builder" style)

The standard 4-step pattern from `examples/49_hopper_gemm_with_collective_builder`:

```cpp
// Step 1: Build the collective mainloop
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    TileShape_MNK, ClusterShape_MNK,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;

// Step 2: Specify the epilogue
using CollectiveEpilogue = cutlass::epilogue::collective::DefaultEpilogue<
    ElementC,
    cutlass::gemm::TagToStrideC_t<LayoutC>,
    cutlass::gemm::TagToStrideC_t<LayoutC>,
    cutlass::epilogue::thread::LinearCombination<
        ElementC, 1, ElementAccumulator, ElementAccumulator>>;

// Step 3: Compose at the kernel layer
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int,int,int,int>,     // ProblemShape [M,N,K,L]
    CollectiveMainloop,
    CollectiveEpilogue>;

// Step 4: Wrap with device adapter
using GemmHandle = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

### CollectiveMma — Full Expert Signature

```cpp
namespace cutlass::gemm::collective {
template <
  class DispatchPolicy,        // ← most important; selects mainloop kernel
  class TileShape,
  class ElementA,
  class StrideA,               // cute::Stride, rank-3: [outer, inner, batch]
  class ElementB,
  class StrideB,
  class TiledMma,              // cute::TiledMma instance
  class GmemTiledCopyA,        // cute::TiledCopy for global→shared
  class SmemLayoutAtomA,       // cute::Layout, rank-2: [outer, inner]
  class SmemCopyAtomA,         // Copy_Atom for shared→register
  class TransformA,
  class GmemTiledCopyB,
  class SmemLayoutAtomB,
  class SmemCopyAtomB,
  class TransformB>
struct CollectiveMma { ... };
}
```

Key points:
- Accumulator type is derived from `TiledMma::ValTypeC` (not a separate arg)
- `ElementA`/`ElementB` can differ from `TiledMma::ValTypeA`/`ValTypeB` — TMA
  or user transforms can perform type conversions in-flight
- Header: `cutlass/gemm/collective/collective_mma.hpp`

---

## 4. Dispatch Policies (DispatchPolicy)

The `DispatchPolicy` tag selects which mainloop specialisation is used and
which kernel schedules are compatible.

### Example: Hopper TMA warp-specialised

```cpp
template<
  int Stages_,
  class ClusterShape_ = Shape<_1,_1,_1>,
  class KernelSchedule = KernelTmaWarpSpecializedCooperative>
struct MainloopSm90TmaGmmaWarpSpecialized {
  constexpr static int Stages = Stages_;
  using ClusterShape = ClusterShape_;
  using ArchTag = arch::Sm90;
  using Schedule = KernelSchedule;
};
```

### Available Kernel Schedules

```cpp
struct KernelCpAsyncWarpSpecialized { };
struct KernelCpAsyncWarpSpecializedPingpong { };
struct KernelCpAsyncWarpSpecializedCooperative { };
struct KernelTma { };
struct KernelTmaWarpSpecialized { };
struct KernelTmaWarpSpecializedPingpong { };
struct KernelTmaWarpSpecializedCooperative { };
```

A **warp-specialised** kernel splits warps into producer (data-loading) and
consumer (MMA) roles. This hides memory latency by overlapping data movement
with compute.

---

## 5. CuTe Core — Layout

### Definition

A `Layout` is a pair `(Shape, Stride)` that maps from a coordinate space to a
linear index:

```
index = inner_product(natural_coordinate, stride)
```

### Key types

```cpp
// Static integer (compile-time)
Int<4>{}   // or _4 shorthand

// Dynamic integer (run-time)
int n = ...;

// Shape and Stride are IntTuples
make_shape(Int<2>{}, Int<4>{})     // (2,4)  → static
make_shape(Int<2>{}, n)            // (2,n)  → mixed

// Layout construction
auto L = make_layout(make_shape(Int<2>{},Int<4>{}));
// → (2,4):(1,2)   ← default LayoutLeft (column-major prefix product)

auto L = make_layout(make_shape(Int<2>{},4),
                     make_stride(Int<12>{},Int<1>{}));
// → (2,4):(12,1)  ← explicit stride

// Hierarchical (multi-mode) layout
auto L = make_layout(make_shape (2, make_shape (2,2)),
                     make_stride(4, make_stride(2,1)));
// → (2,(2,2)):(4,(2,1))
```

### Layout notation

CUTLASS docs write layouts in `Shape:Stride` form:
- `_N` = static integer N
- `(a,b):(s,t)` = 2-D layout

### Coordinate flavours

Every Layout accepts:
- **1-D integer** — colexicographic scan over all elements
- **R-D coordinate** — one integer per rank  (e.g. `L(m, n)`)
- **h-D natural coordinate** — mirrors the hierarchical shape

```
For shape (3,(2,3)):
  1-D coord 16  ≡  2-D coord (1,5)  ≡  h-D coord (1,(1,2))
  index = crd2idx((1,(1,2)), shape, stride)
        = 1*stride[0] + 1*stride[1][0] + 2*stride[1][1]
```

### Key operations

| Operation | Meaning |
|-----------|---------|
| `rank(L)` | Number of modes |
| `size(L)` | Total elements (product of shape) |
| `cosize(L)` | Size of codomain (max index + 1) |
| `shape<I>(L)` | Shape of mode I |
| `stride<I>(L)` | Stride of mode I |
| `layout<I>(L)` | Sublayout of mode I |
| `select<I,J>(L)` | Keep only modes I, J |
| `group<B,E>(L)` | Merge modes B..E into one multi-mode |
| `flatten(L)` | Remove all hierarchy |
| `print_layout(L)` | Print 2-D table to stdout |
| `print_latex(L)` | LaTeX for color-coded diagram |

### LayoutLeft vs LayoutRight

```cpp
// LayoutLeft → column-major prefix product (default)
make_layout(Shape<_2,_4>{}, LayoutLeft{})
// → (2,4):(1,2)

// LayoutRight → row-major prefix product
make_layout(Shape<_2,_4>{}, LayoutRight{})
// → (2,4):(4,1)
```

---

## 6. CuTe Core — Tensor

A `Tensor` = `Layout` + pointer (data array):

```cpp
// From a raw pointer
float* ptr = ...;
auto tensor = make_tensor(ptr, make_shape(M, N), make_stride(N, 1));

// Access
tensor(m, n);          // → ptr[m*N + n]
tensor(i);             // → 1-D access
```

- `Tensor` lives in any memory space: global, shared, register.
- Layout stays the same; the iterator type encodes memory space.

---

## 7. CuTe Core — Atom

An **Atom** is the smallest indivisible group of threads + data for a
hardware-accelerated math or copy instruction.

```
Mma_Atom   →  wraps a specific hardware MMA instruction (e.g. sm80 F16 tensorcore)
Copy_Atom  →  wraps a specific copy instruction (e.g. cp.async, TMA)
```

Atoms use CuTe Layouts to express the required thread and value dimensions —
all fixed at compile time.

See: `include/cute/arch/` (raw wrappers) and `include/cute/atom/` (meta-info + partitioning).

---

## 8. CuTe Core — TiledMma and TiledCopy

`TiledMma` = an `Mma_Atom` tiled over threads and data to cover the CTA-level tile.  
`TiledCopy` = a `Copy_Atom` tiled similarly for data movement.

```
make_tiled_mma(atom, ...)  →  TiledMma that covers the full thread block
cute::gemm(tiled_mma, a, b, c)  →  dispatches the inner loop
cute::copy(tiled_copy, src, dst) →  dispatches the copy
```

The "tiled" layer is exactly where CUTLASS 2.x's warp-level concepts lived.
CUTLASS 3.x makes them composable via the atom + tiling decomposition.

**Visualisation:**
```cpp
print_latex(tiled_mma)    // generates color-coded LaTeX of thread/value layout
print_latex(tiled_copy)
```

---

## 9. Swizzle

`Swizzle<B, M, S>` is a bijective bit-manipulation transform applied to a
Layout's index to avoid shared memory bank conflicts.

It interleaves bits of the row and column address so that threads in the same
warp always access distinct banks.

Formula (conceptually): `swizzle_index = col XOR (row >> S)`  

Where B = bits to XOR, M = mask bits, S = shift amount.

Used in `SmemLayoutAtomA`/`SmemLayoutAtomB` inside `CollectiveMma`.

---

## 10. Async Pipeline (Latency Hiding)

Multi-stage pipeline (`Stages` in the dispatch policy) enables:
1. **Producer warps** issue `cp.async` / TMA loads for tile `k+1`
2. **Consumer warps** compute MMA on tile `k`

Both happen concurrently, hiding ~400 cycle HBM latency.

Hardware primitives:
- Pre-Hopper: `cp.async` + barriers (`__pipeline_commit`, `__pipeline_wait_prior`)
- Hopper: **TMA** (Tensor Memory Accelerator) + async barriers in HW

`StageCountAuto` computes max stages given shared memory budget (assumes 1 CTA/SM).

---

## 11. GemmUniversal — Kernel layer

```cpp
namespace cutlass::gemm::kernel {

template <
  class ProblemShape,          // cute::Shape<int,int,int,int>  [M,N,K,L]
  class CollectiveMainloop,
  class CollectiveEpilogue,
  class TileScheduler_ = void>
class GemmUniversal;

} // namespace
```

- **Stateless**: caller (Device adapter) manages all kernel state via `Params`
- **Universal**: accepts both 3.x and 2.x mainloops (detected via `IsCutlass3GemmKernel`)
- Specialisations in `include/cutlass/gemm/kernel/sm*_gemm_*.hpp`

---

## 12. GemmUniversalAdapter — Device layer

```cpp
namespace cutlass::gemm::device {

template <class GemmKernel_>
class GemmUniversalAdapter;

}
```

- **Stateful, reusable** handle — maps user `Arguments` → kernel `Params`
- Sets up grid, handles extended CUDA launch API for cluster support
- Does NOT specify grid shape — the kernel controls that

---

## 13. Epilogue

- Lives in `include/cutlass/epilogue/collective/`
- `DefaultEpilogue`: standard α·A·B + β·C linear combination
- `Epilogue`: more flexible; supports fusion of element-wise ops
- Can be used with non-GEMM operations too (namespace is separate from `gemm::`)

---

## 14. CollectiveBuilder — Convenience Interface

For users who just want a working mainloop without expert parameters:

```cpp
cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,            // e.g. arch::Sm80
    OpClass,            // e.g. arch::OpClassTensorOp
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    TileShape_MNK,      // cute::Shape<_128, _128, _32>
    ClusterShape_MNK,   // cute::Shape<_1, _1, _1>
    StageCountAuto,
    KernelScheduleAuto
>::CollectiveOp;
```

- `StageCountAuto` → maximise smem utilisation at 1 CTA/SM
- `KernelScheduleAuto` → picks best schedule for the given arch + op class
- Note: builder is **beta**, currently only SM90 tensorop fully supported
- Reference example: `examples/49_hopper_gemm_with_collective_builder`

---

## 15. Key Header Locations

```
include/
├── cutlass/
│   ├── gemm/
│   │   ├── device/gemm_universal_adapter.h      ← GemmUniversalAdapter
│   │   ├── kernel/gemm_universal.hpp             ← GemmUniversal (3.x)
│   │   ├── kernel/sm90_gemm_tma_warpspecialized*.hpp
│   │   ├── collective/collective_mma.hpp         ← CollectiveMma
│   │   ├── collective/collective_builder.hpp     ← CollectiveBuilder
│   │   └── kernel/sm90_tile_scheduler.hpp        ← Persistent tile scheduler
│   └── epilogue/
│       └── collective/                           ← DefaultEpilogue, Epilogue
└── cute/
    ├── layout.hpp                                ← Layout core
    ├── tensor.hpp                                ← Tensor core
    ├── algorithm/                                ← copy(), gemm(), fill(), clear()
    ├── arch/                                     ← Raw MMA/copy instruction wrappers
    ├── atom/                                     ← Mma_Atom, Copy_Atom + meta-info
    │   ├── mma_atom.hpp
    │   └── copy_atom.hpp
    ├── container/tuple.hpp                       ← cute::tuple
    └── util/debug.hpp                            ← thread(), thread0(), print helpers
```

---

## 16. Official Doc URLs

| Topic | URL |
|-------|-----|
| Home | https://docs.nvidia.com/cutlass/latest/index.html |
| Quick Start | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/quickstart.html |
| CUTLASS 3.x design | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_design.html |
| GEMM API 3.x | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html |
| Efficient GEMM | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html |
| Layouts (2.x) | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/layout.html |
| Terminology | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/terminology.html |
| Code organisation | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/code_organization.html |
| CuTe quickstart | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html |
| CuTe Layouts | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html |
| CuTe Layout Algebra | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html |
| CuTe Tensor | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/03_tensor.html |
| CuTe Algorithms | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/04_algorithms.html |
| CuTe MMA Atom | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html |
| CuTe GEMM tutorial | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0x_gemm_tutorial.html |
| CuTe Predication | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0y_predication.html |
| CuTe TMA Tensors | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0z_tma_tensors.html |
| Backwards compat | https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_backwards_compatibility.html |

### Key GitHub Examples

| Example | What it shows |
|---------|--------------|
| `examples/00_basic_gemm/` | Simplest end-to-end (2.x API) |
| `examples/48_hopper_warp_specialized_gemm/` | Hopper 3.x expert API |
| `examples/49_hopper_gemm_with_collective_builder/` | 3.x builder (recommended starting point) |
| `examples/cute/tutorial/` | CuTe step-by-step tutorials |

---

## 17. Glossary (Canonical Definitions)

| Term | Definition |
|------|-----------|
| **Layout** | A `(Shape, Stride)` pair. Maps coordinates → linear memory offset. Core CuTe abstraction. |
| **Shape** | An `IntTuple` defining the coordinate space dimensions. Can be hierarchical. |
| **Stride** | An `IntTuple` defining steps per coordinate axis. Inner product with coordinate = index. |
| **Tensor** | A `Layout` + pointer. The indexed memory view. |
| **Atom** | Smallest indivisible (thread-count, data-count) unit for a hardware instruction. |
| **TiledMma** | An `Mma_Atom` tiled over threads and data to fill the CTA tile. |
| **TiledCopy** | A `Copy_Atom` tiled similarly for data movement. |
| **CollectiveMma** | CTA-level mainloop. Ties tile shape, copy strategy, MMA, and pipeline together. |
| **DispatchPolicy** | Tag type that selects a specific `CollectiveMma` specialisation. |
| **GemmUniversal** | Stateless kernel: composes `CollectiveMma` + epilogue. |
| **GemmUniversalAdapter** | Stateful host handle. Maps user Arguments → kernel Params, launches grid. |
| **Swizzle<B,M,S>** | Bit-XOR transform on smem layout index to eliminate bank conflicts. |
| **Fragment** | Register-backed array; a thread's portion of a tile. |
| **Tile** | A partition of a tensor with compile-time-known shape and layout. |
| **Warp-specialised** | Kernel schedule where certain warps are producers (load) and others consumers (MMA). |
| **Persistent kernel** | Kernel that loops over multiple tiles without re-launching (uses tile scheduler). |
| **TMA** | Tensor Memory Accelerator — Hopper HW engine for async bulk transfers. |
| **cp.async** | Ampere async shared-memory copy instruction (pre-TMA). |
| **StageCountAuto** | Compiler computes max pipeline stages from smem budget. |
| **KernelScheduleAuto** | Compiler picks best schedule for arch + op class. |

---

## 18. Per-Article API Relevance

| Article | Core APIs to cover | Key code pattern |
|---------|--------------------|-----------------|
| 1 — The Why | `GemmUniversal`, `CollectiveMma` (overview only) | 4-line type declaration contrast vs 120-line CUDA |
| 2 — Mental Model | Hierarchy table, `CollectiveMma`, `TiledCopy`, memory levels | Pseudocode loop nest; class-to-level table |
| 3 — Layouts | `Layout`, `Shape`, `Stride`, `Tensor`, `Swizzle` | `make_layout`, `print_layout`, swizzle pattern |
| 4 — Thread/Value Layouts | `TiledMma`, `TiledCopy`, `Mma_Atom`, thread value mapping | `print_latex` visualisation; value layout splits |
| 5 — Full Kernel | All of the above composed; `CollectiveBuilder`, epilogue | Full working Ampere kernel code walkthrough |

---

## 19. Common Gotchas / Things That Confuse Engineers

1. **`StrideA` is rank-3** even for 2-D matrices: `[outer, inner, batch]`. Easy to
   forget the batch mode.
2. **Accumulator type** is not a top-level template arg to `CollectiveMma` — it
   comes from `TiledMma::ValTypeC`.
3. **`LayoutLeft` is column-major** (stride-1 in the first dimension). C/C++
   arrays are row-major; NumPy default is row-major. Check assumptions.
4. **Hierarchical shapes** like `(2,(2,2))` are *not* 3-D — they are 2-D with a
   multi-mode. Rank = 2, but the second mode has depth 2.
5. **Swizzle is not optional** for high-performance smem layouts — without it,
   128-bit loads can hit 32-way bank conflicts (1/32nd of peak bandwidth).
6. **CollectiveBuilder is beta** and currently only supports SM90 tensor-op
   kernels fully. For Ampere, use the expert API or find a 3.x Ampere example.
7. **`print` on device is expensive** — even dead code paths may slow down the
   kernel. Remove all CuTe print calls before benchmarking.
8. **`size`** returns the domain count; **`cosize`** returns the codomain size
   (max index + 1). These differ for non-injective layouts (e.g., broadcast).
