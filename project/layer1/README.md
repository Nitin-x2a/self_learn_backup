# Layer 1: Inference Fundamentals

## What You'll Learn
What physically happens when a local LLM generates text. Where CPU, GPU, RAM, and VRAM fit in. Why quantization works. What the actual bottleneck is.

## Prerequisites
- Basic understanding of what a neural network is (layers, weights, matrix multiplication)
- A machine with a GPU (or willingness to run CPU-only and observe the difference)

---

## Part 1: The Physical Reality of Token Generation

### What is a "model"?
A model file is just a big pile of numbers (weights). A 7B parameter model has 7 billion floating point numbers. At full precision (FP16 = 2 bytes each), that's ~14 GB just to STORE the model.

### What happens when you generate ONE token?

```
Input tokens → [Matrix Multiplications through all layers] → Probability distribution → Sample one token
```

For a 7B model, generating a single token requires:
- Reading ~14 GB of weights from memory
- Performing billions of multiply-accumulate operations
- Doing this for EVERY layer (32+ layers typically)
- The output is a probability over ~32,000 possible next tokens
- You sample one, append it, and repeat

### The Two Phases

**Prefill (processing your prompt):**
- All input tokens processed IN PARALLEL
- This is compute-bound (lots of math, GPU loves this)
- GPU utilization is high — matmul hardware is fully busy

**Decode (generating output, one token at a time):**
- Each new token depends on the previous one — SEQUENTIAL
- For each token: load all weights from memory, do relatively little math per weight
- This is MEMORY BANDWIDTH-bound (waiting for data to arrive, not waiting for math)
- GPU compute units are mostly IDLE, waiting for memory

### Why GPU?
- GPU has high memory bandwidth (e.g., A100: ~2039 GB/s)
- GPU has thousands of cores for parallel matmul (prefill phase)
- CPU memory bandwidth is much lower (~50 GB/s for typical DDR4/DDR5)

### Why is decode slow?
- You need to read ~14 GB of weights for EACH token
- At 936 GB/s bandwidth: 14 GB / 936 GB/s ≈ 15ms per token ≈ ~66 tokens/sec (theoretical max)
- Real world is worse due to overhead, KV cache reads, etc.
- On CPU at 50 GB/s: 14 GB / 50 GB/s = 280ms per token ≈ ~3.5 tokens/sec

### What is Quantization?
Compressing weights from 16-bit to 4-bit (or 8-bit, 5-bit, etc.)
- 7B model at FP16: ~14 GB
- 7B model at Q4: ~4 GB
- Fewer bytes to read per token → faster generation (bandwidth bound!)
- Some precision lost, but surprisingly little quality loss at Q4 for 7B+ models

### The Key Insight
**Decode speed ≈ model size in memory / memory bandwidth**

Everything else is secondary. This is why:
- Quantization helps (smaller model in memory)
- Bigger GPU VRAM helps (fit the model without offloading)
- More memory bandwidth helps (faster reads)
- More compute cores barely help during decode (you're not compute-bound)

---

## Part 2: Where Things Live

```
┌─────────────────────────────────────────────────────┐
│ YOUR MACHINE                                         │
│                                                      │
│  ┌──────────────┐         ┌───────────────────────┐ │
│  │     CPU      │         │         GPU           │ │
│  │              │         │                       │ │
│  │  - Agent     │         │  - Model weights      │ │
│  │    loop      │         │  - Matrix multiply    │ │
│  │  - Tool      │         │  - Token generation   │ │
│  │    execution │         │                       │ │
│  │  - I/O       │         │  VRAM: 8-24 GB        │ │
│  │  - Parsing   │         │  Bandwidth: ~900 GB/s │ │
│  │              │         │                       │ │
│  └──────┬───────┘         └───────────┬───────────┘ │
│         │                             │             │
│         ▼                             ▼             │
│  ┌──────────────┐         ┌───────────────────────┐ │
│  │   RAM        │         │       VRAM            │ │
│  │  (System)    │         │   (GPU Memory)        │ │
│  │              │         │                       │ │
│  │  - KV cache  │ ◄─────► │  - Model weights     │ │
│  │    overflow  │  PCIe   │  - KV cache           │ │
│  │  - App state │  bus    │  - Activations        │ │
│  │              │         │                       │ │
│  └──────────────┘         └───────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

**CPU handles:** your Python code, agent logic, tool execution, file I/O, network calls, parsing model output
**GPU handles:** the heavy linear algebra of inference (token generation)
**RAM:** application state, context that doesn't fit in VRAM
**VRAM:** model weights, KV cache (attention memory), intermediate computation

If model doesn't fit in VRAM → spills to RAM → goes over PCIe bus (~16-32 GB/s) → MUCH slower

---

## Part 3: Predict Exercises

Before you run anything, write down your predictions. Then verify.

### Exercise 1.1: Size Estimation
A 13B parameter model at Q4 quantization. How much memory will it need?
- Hint: Q4 = 4 bits per parameter = 0.5 bytes per parameter
- Write your prediction before calculating.

### Exercise 1.2: Speed Prediction
You have an A100-80GB with ~2039 GB/s bandwidth.
- A 7B Q4 model (~4 GB). Predict tokens/sec during decode.
- A 13B Q4 model (~7 GB). Predict tokens/sec during decode.
- A 70B Q4 model (~40 GB). Predict tokens/sec during decode.
- Will all three fit in VRAM simultaneously? (trick question — think about how serving works)

### Exercise 1.3: CPU vs GPU
You run the same 7B Q4 model on:
- A100 GPU with 2039 GB/s bandwidth
- CPU with ~50 GB/s bandwidth (e.g., a typical workstation)
Predict the speed ratio. Then predict: which will produce BETTER QUALITY output? (trick question — think about it)

### Exercise 1.4: Prefill vs Decode
You send a 2000-token prompt and ask for a 100-token response.
- Which phase takes longer? Why?
- If you doubled the prompt length, what gets slower? What stays the same?

### Exercise 1.5: The Bottleneck
Your GPU shows 15% compute utilization during generation. Is this normal? What IS the bottleneck?

---

## Part 4: Hands-On Tasks

### Setup: Spin Up Your A100 Pod

```powershell
# From your Windows terminal:
kubectl --kubeconfig "$env:USERPROFILE\.kube\config-gpu" create -f "$env:USERPROFILE\OneDrive - Intel Corporation\Desktop\a100_x1.txt"

# Shell in:
kubectl --kubeconfig "$env:USERPROFILE\.kube\config-gpu" exec -it nitinsin-a100-x1 -n habana -- bash
```

Once inside the pod, set proxy and verify GPU:
```bash
export http_proxy=http://proxy-dmz.intel.com:912
export https_proxy=http://proxy-dmz.intel.com:912
export HTTP_PROXY=http://proxy-dmz.intel.com:912
export HTTPS_PROXY=http://proxy-dmz.intel.com:912

nvidia-smi   # Should show A100-SXM4-80GB
```

Your pod image already has vLLM installed. To serve a model:
```bash
# Login to HuggingFace (needed for gated models like Llama)
pip install huggingface_hub
huggingface-cli login

# Start vLLM server with a model
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --dtype auto \
  --port 8000
```

This gives you an OpenAI-compatible API at `http://localhost:8000`.

### Task 1.1: Observe idle vs. active GPU
1. Run `nvidia-smi` before starting vLLM. Note: VRAM used (baseline), GPU utilization.
2. Start vLLM with Llama-3.2-3B-Instruct (see above).
3. In a second shell (exec into pod again), run: `watch -n 1 nvidia-smi`
4. Note: how much VRAM did just LOADING the model consume?
5. Now hit the API with a request:
   ```bash
   curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
     "model": "meta-llama/Llama-3.2-3B-Instruct",
     "messages": [{"role": "user", "content": "Write a 500-word essay about memory bandwidth."}]
   }'
   ```
6. Watch nvidia-smi during generation: GPU utilization % during prefill vs decode.

### Task 1.2: Compare model sizes
Run vLLM with different models (restart the server each time):
1. `meta-llama/Llama-3.2-3B-Instruct` (~6 GB FP16)
2. `meta-llama/Llama-3.1-8B-Instruct` (~16 GB FP16)
3. `meta-llama/Llama-3.1-70B-Instruct --quantization awq` (~40 GB, this is where 80GB shines!)

For each, send the same prompt and record:
- VRAM usage (from nvidia-smi)
- Response time and tokens/sec (vLLM prints stats in its logs)
- Does the speed ratio match model size ratio?
- How does 70B FEEL compared to 3B? (speed, quality)

### Task 1.3: Quantization comparison
On the A100 you can run the SAME model at different precisions:
1. `meta-llama/Llama-3.1-8B-Instruct` with `--dtype float16` (full precision, ~16 GB)
2. `meta-llama/Llama-3.1-8B-Instruct` with `--quantization awq` (4-bit, ~4-5 GB)

Same prompt, compare:
- Speed (tokens/sec from vLLM logs)
- VRAM usage
- Output quality (subjective — try math, reasoning, creative writing)
- Try to find a prompt where quantized gives a noticeably worse answer.
  (This is harder than you think — that's the point.)

### Task 1.4: Saturating the GPU
The A100 has 80 GB VRAM. Let's explore the edges:
1. Load the 70B model. Run `nvidia-smi` — how much VRAM left for KV cache?
2. Send a very long prompt (paste a few pages of text). Watch VRAM grow (KV cache filling).
3. Send multiple concurrent requests (open several terminals, curl at same time).
   Does GPU utilization change? Does VRAM grow? Does speed per request drop?
4. Find the breaking point: how many concurrent long-context requests before you OOM?

---

## Part 5: Reflect

After completing the tasks, answer:
1. What was the biggest gap between your predictions and reality?
2. Can you now explain in one sentence why quantization speeds things up?
3. If someone asked "should I buy a GPU with more VRAM or more compute cores for local LLMs?" — what would you say?
4. Where does the CPU fit into an agentic system vs. the GPU?

---

## When You're Done
You should be able to:
- Predict approximate tokens/sec for a given model size + hardware
- Explain why decode is memory-bandwidth-bound
- Explain what quantization trades and why it's worth it
- Know where the CPU vs GPU boundaries are in a local agent system

→ Move on to `layer2/` when ready.
