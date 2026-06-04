# Layer 2: Model Serving

## What You'll Learn
How a local model becomes an API. What happens between your HTTP request and the generated tokens. KV cache, context windows, batching. How to measure and reason about latency.

## Prerequisites
- Completed Layer 1 (you understand inference, bandwidth, quantization)
- A100 pod running with vLLM serving a model

---

## Part 1: From Binary Weights to an API

### What does a "model server" do?

```
Your code                    Model Server                     GPU
   │                             │                            │
   │  POST /chat/completions     │                            │
   │  {"messages": [...]}        │                            │
   │ ──────────────────────────► │                            │
   │                             │  1. Tokenize input         │
   │                             │  2. Load/check KV cache    │
   │                             │  3. Send to GPU ──────────►│
   │                             │                            │ Prefill
   │                             │                   ◄────────│ (parallel)
   │                             │  4. Decode loop:           │
   │                             │     token ──────────────►  │
   │                             │            ◄────────────── │ one token
   │                             │     token ──────────────►  │
   │                             │            ◄────────────── │ one token
   │                             │     ...                    │
   │  {"content": "..."}         │                            │
   │ ◄────────────────────────── │  5. Detokenize, return     │
   │                             │                            │
```

The server handles: tokenization, scheduling, KV cache management, streaming, concurrency.
Your code just sends HTTP and gets text back.

### Tokenization
- Text → integer IDs (e.g., "Hello world" → [15496, 995])
- Each model has its own tokenizer (vocabulary of ~32K-128K tokens)
- Tokens ≠ words. "unhappiness" might be ["un", "happiness"] or ["unhapp", "iness"]
- Token count determines: context usage, prefill cost, billing (for cloud APIs)

### The KV Cache
- During generation, each layer stores Key and Value vectors for every past token
- This is the model's "memory" of what came before
- Size: proportional to (num_layers × context_length × hidden_dim)
- For a 7B model at 4K context: ~1-2 GB of VRAM just for KV cache
- This is why long conversations eat VRAM even though the model size stays the same

### Context Window
- Maximum number of tokens the model can "see" at once
- Fixed at training time (though rope scaling can extend it)
- Once full: either truncate old messages, summarize, or fail
- For agents: context management becomes a critical design decision

### What Happens with Concurrent Requests?
- Naive: queue them, process one at a time
- Better: continuous batching — interleave decode steps from multiple requests (vLLM does this!)
- Each request has its own KV cache → more VRAM per concurrent user
- This is why cloud providers need massive GPU clusters

---

## Part 2: The API Contract

vLLM exposes an OpenAI-compatible API. Understanding this contract is crucial because every framework uses the same format.

```
POST http://localhost:8000/v1/chat/completions

{
  "model": "meta-llama/Llama-3.2-3B-Instruct",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"}
  ],
  "temperature": 0.7,
  "stream": true
}
```

Key parameters:
- `temperature`: randomness in sampling (0 = deterministic, 1 = creative, >1 = chaos)
- `stream`: get tokens as they're generated vs. wait for full response
- `max_tokens`: stop after N generated tokens (safety valve)
- `stop`: stop sequences (model stops generating when it emits these)

### Streaming
Without streaming: wait 5-30 seconds for full response, then get it all at once.
With streaming: get each token as it's generated (~15-60ms apart). Better UX. Same total time.

---

## Part 3: Predict Exercises

### Exercise 2.1: KV Cache Impact
You're running a 7B Q4 model (~4 GB weights). Your GPU has 12 GB VRAM.
- With a 2K context conversation, how much VRAM is KV cache using? (~0.5-1 GB)
- At what context length will you start running out of VRAM?
- What happens when VRAM fills up?

### Exercise 2.2: Latency Breakdown
You send a 500-token prompt and get a 200-token response.
Break down where time is spent:
- Tokenization: how long?
- Prefill (500 tokens, parallel): how long?
- Decode (200 tokens, sequential): how long?
- Detokenization + HTTP overhead: how long?
Which dominates?

### Exercise 2.3: Temperature Intuition
Same prompt, three temperatures: 0.0, 0.7, 1.5
- Predict: will speed differ? Why or why not?
- Predict: run the same prompt 3 times at temp=0. What happens?
- Predict: run the same prompt 3 times at temp=1. What happens?

### Exercise 2.4: The Concurrency Question
Two users send requests simultaneously to your vLLM server.
- What happens? Do they run in parallel? (hint: vLLM uses continuous batching)
- How does this differ from a naive one-at-a-time server?
- What's the bottleneck for concurrent inference on a single A100?

---

## Part 4: Hands-On Tasks

### Task 2.1: Raw API Calls
Don't use any library. Use `curl` or Python `requests` directly.

```python
import requests
import json

response = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "meta-llama/Llama-3.2-3B-Instruct",
    "messages": [{"role": "user", "content": "Explain what an API is in one sentence."}],
    "stream": False
})
print(response.json())
```

1. Make it work.
2. Print the full response JSON. Understand every field.
3. Find: how many tokens were in your prompt? In the response? (check `usage` field)

### Task 2.2: Streaming
```python
import requests
import json

response = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "meta-llama/Llama-3.2-3B-Instruct",
    "messages": [{"role": "user", "content": "Count from 1 to 20."}],
    "stream": True
}, stream=True)

for line in response.iter_lines():
    if line:
        # Parse the SSE format
        # Print each token as it arrives
        pass
```

1. Implement the streaming parser.
2. Time the gap between tokens. Is it consistent? Why or why not?
3. How long before the FIRST token arrives vs. last? (This is "time to first token" — TTFT)

### Task 2.3: Context Window Experiment
1. Send a short prompt (50 tokens). Note the TTFT and decode speed.
2. Send a long prompt (2000+ tokens). Note the TTFT and decode speed.
3. Compare: what got slower? What stayed the same? Why?

### Task 2.4: Build a Measurement Tool
Write a Python script that:
1. Sends a prompt to vLLM
2. Measures: TTFT, total time, tokens/sec (decode), prompt tokens, completion tokens
3. Prints a clean summary

This tool will be useful in later layers for benchmarking.

### Task 2.5: Conversation State
The API is STATELESS. The server doesn't remember previous messages.
1. Send: "My name is Alex"
2. Send: "What is my name?" (in a NEW request, no history)
3. Observe: it doesn't know.
4. Now send both messages in the `messages` array. Observe: it works.
5. Understand: YOUR code manages conversation history, not the server.

---

## Part 5: Reflect

1. Where does the server's job end and your code's job begin?
2. Why is conversation state YOUR responsibility, not the server's?
3. If you're building an agent that uses tools, what's the minimum your code needs to do between model calls?
4. What's the relationship between context window size and agent capability?

---

## Key Takeaways
- The model server is a STATELESS token generator with an HTTP interface
- Your code owns: message history, context management, tool execution, state
- KV cache is the hidden VRAM cost — grows with conversation length
- TTFT depends on prompt length (prefill), decode speed depends on model size (bandwidth)
- This stateless design is exactly why an "agent loop" is needed (Layer 4)

→ Move on to `layer3/` when ready.
