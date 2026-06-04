# Layer 6: Framework Comparison & What's Next

## What You'll Learn
Now that you've built an agent from scratch, look at what frameworks do — what they abstract, what they add, what they hide. Evaluate them with informed eyes. Decide what to keep custom and what to adopt.

## Prerequisites
- Completed Layers 1-5 (you have a working agent you built yourself)

---

## Part 1: What You Built vs. What Frameworks Provide

### Your Agent Has:
- Model serving (via vLLM)
- Tool calling (schema + parsing + execution)
- Agent loop (ReAct pattern)
- Error handling (retries, validation)
- Tool registry
- Basic observability (timing, logging)

### What Frameworks Add:

| Feature | Your Code | LangGraph | CrewAI | AutoGen |
|---------|-----------|-----------|--------|---------|
| Agent loop | Manual while loop | State machine / graph | Built-in | Conversation-based |
| Tool calling | Manual parse | Structured | Structured | Structured |
| Multi-agent | Not yet | Graph of agents | Role-based crews | Chat between agents |
| Memory | Message list | Checkpoints, stores | Short/long-term | Context management |
| Streaming | Manual SSE parse | Built-in callbacks | Built-in | Built-in |
| Error recovery | Manual retries | Configurable | Configurable | Configurable |
| Human-in-loop | Not yet | Interrupt + resume | Approval steps | Approval steps |
| Observability | Print statements | LangSmith integration | Built-in logging | Built-in logging |

### What Frameworks HIDE (and why that's a tradeoff):

1. **The actual prompt being sent** — frameworks build prompts internally; hard to debug
2. **Token usage** — abstracted away, but costs money/time
3. **Failure modes** — retries happen silently, you don't see them
4. **Model-specific quirks** — each model needs different prompting, frameworks try to be universal

---

## Part 2: Framework Deep Dives

### LangGraph (Recommended for Learning)
- Agents as state machines (graphs with nodes and edges)
- Explicit control flow: you SEE the decision points
- Checkpointing: pause and resume agent state
- Best for: complex workflows with branching logic

```python
# Conceptual LangGraph structure:
# 
# START → plan → execute_tool → check_result → {
#    if done → END
#    if error → retry (max 3) → check_result
#    if more_work → plan
# }
```

Why it's good for learning: it makes you DRAW the agent logic explicitly.

### CrewAI
- Multiple agents with "roles" that collaborate
- Good mental model: a "team" of specialists
- Less control over individual steps
- Best for: tasks that naturally decompose into roles

### AutoGen (Microsoft)
- Agents that "chat" with each other
- Flexible but can be chaotic
- Best for: research, experimentation

### When to Use a Framework vs. Roll Your Own
**Use a framework when:**
- You need multi-agent coordination
- You need production features (persistence, human-in-loop, observability)
- You're building for others, not just learning

**Keep it custom when:**
- Your use case is simple (single agent, few tools)
- You need full control over prompts and behavior
- You're optimizing for a specific model's quirks
- You want to understand every failure

---

## Part 3: Hands-On Tasks

### Task 6.1: Rewrite in LangGraph
Take your Layer 5 agent and rewrite it using LangGraph.
1. `pip install langgraph langchain-community`
2. Define your tools as LangChain tools
3. Build the graph: plan → execute → check → loop
4. Compare: lines of code, clarity, debuggability

### Task 6.2: Multi-Agent Experiment (CrewAI)
Imagine two agents:
- "File Analyst" — reads files, understands content
- "Document Writer" — creates Word documents from instructions

1. `pip install crewai`
2. Define both agents with roles and goals
3. Give them a task: "Analyze all text files and create a summary Word document"
4. Observe: how do they communicate? Is it better than one agent doing both?

### Task 6.3: Framework vs. Custom Benchmark
Same task, three implementations:
1. Your custom agent (Layer 5)
2. LangGraph version
3. CrewAI version

Compare:
- Time to complete the task
- Number of model calls
- Total tokens used
- Quality of output
- Which was easiest to debug when something went wrong?

### Task 6.4: Choose Your Path
Based on everything you've learned, decide:
1. What will you use for your document agent going forward?
2. What parts stay custom, what parts use a framework?
3. What would you build next? (ideas: PDF support, OCR, voice input, web UI)

---

## Part 4: Reflect (On the Whole Journey)

1. What's the most important thing you learned that you couldn't have gotten from a tutorial?
2. If you were explaining "what an AI agent is" to someone technical, what would you say differently now?
3. What's the weakest link in a local agent system? (model quality? tools? context window? all of the above?)
4. Would you use a local agent for real work? When yes, when no?
5. What would make local agents actually competitive with cloud? (better models? longer context? faster inference?)

---

## Where To Go From Here

**If you want to improve the agent:**
- Add PDF support (pymupdf / pdfplumber)
- Add a web UI (Gradio or Streamlit — simple)
- Add voice input (whisper.cpp — also runs locally)
- Add RAG (embed documents, search by meaning)

**If you want to go deeper on inference:**
- Try different quantization methods (GGUF Q4_K_M vs Q5_K_S vs Q8)
- Try speculative decoding (draft model + verify)
- Try running on different hardware (compare AMD vs NVIDIA, different RAM speeds)
- Build a batch processing pipeline

**If you want to go deeper on agents:**
- Implement planning (model creates a plan first, then executes steps)
- Implement reflection (model evaluates its own output)
- Implement multi-agent debate (two models critique each other)
- Try model routing (small model for simple tasks, large model for hard ones)

---

## Key Takeaways for the Whole Project
1. An LLM is a stateless token predictor. Everything else is built AROUND it.
2. Agents = loop + tools + memory. That's the entire concept.
3. The bottleneck is almost always inference speed and model quality, not your code.
4. Frameworks are useful but understanding the internals makes you 10x better at using them.
5. Local models are good enough for constrained tasks; cloud models win on open-ended reasoning.
