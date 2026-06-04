# Local Agent Framework: Learning Project

## Goal
Build a local agentic system for document manipulation (starting with plain text, graduating to Word/PDF).
The real goal is learning — inference, hardware, agent loops, tool design — from first principles.

## Learning Strategy (per layer)

1. **Read/Explain** — first-principles, intuitive, grounded in physical reality
2. **Predict** — given a scenario, predict outcomes BEFORE running anything
3. **Build** — small focused coding task, wrestle with it
4. **Reflect** — what surprised you? what broke your mental model?

## Layers

| Layer | Topic | Outcome |
|-------|-------|---------|
| 1 | Inference Fundamentals | Understand token generation, GPU vs CPU roles, quantization, memory bandwidth |
| 2 | Model Serving | Set up vLLM, understand the API, KV cache, measure latency |
| 3 | Tool Calling | Build one tool, wire it to model output, handle failures |
| 4 | Agent Loop | Build ReAct loop from scratch — no framework |
| 5 | Multi-tool Orchestration | Add tools, build router, understand bottlenecks |
| 6 | Framework Comparison | Look at LangGraph/CrewAI with informed eyes |

## Tool Progression
- Layers 1-4: plain text files (read, write, search, transform)
- Layer 5: add Word (python-docx)
- Layer 6+: optionally add PDF

## Tech Stack
- Python
- vLLM for model serving (already on the A100 pod)
- No frameworks until Layer 6 (build from scratch first)

## How to Use This Repo
- Each layer has its own folder: `layer1/`, `layer2/`, etc.
- Each folder has: `README.md` (explanation + exercises), `exercises/`, `code/`
- Start a fresh Claude session per layer, point it to the layer's README
- Your solutions go in `exercises/`
