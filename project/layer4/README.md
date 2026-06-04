# Layer 4: The Agent Loop

## What You'll Learn
How to turn a single model call into an autonomous agent. The ReAct pattern. When to stop. How to handle context growth. Memory and state management. Building this from scratch — no framework.

## Prerequisites
- Completed Layer 3 (you can make tool calls, parse results, handle errors)
- Your tools from Layer 3 working

---

## Part 1: Why Do We Need a Loop?

### The Problem
A single model call can do ONE thing:
- Answer a question, OR
- Call a tool

But real tasks need MULTIPLE steps:
- "Organize my notes by topic" → list files, read each one, categorize, move/rename

Without a loop, you'd need to manually send each tool result back and wait for the next action.

### The Agent Loop (ReAct Pattern)

```
while not done:
    response = model.generate(messages)

    if response is a tool call:
        result = execute_tool(response.tool_call)
        messages.append(tool_result(result))
    elif response is final answer:
        done = True
        return response.text
    else:
        # Model is "thinking" — might add reasoning to messages
        messages.append(response)
```

That's it. An agent is a LOOP around a model call.

### ReAct = Reasoning + Acting

```
Thought: I need to find what files exist first.
Action: list_files("./workspace")
Observation: ["notes.txt", "todo.txt", "ideas.txt"]

Thought: Let me read each file to understand the contents.
Action: read_file("./workspace/notes.txt")
Observation: "Meeting notes from Monday..."

Thought: This is a meeting note. Let me check the next file.
Action: read_file("./workspace/todo.txt")
Observation: "Buy groceries, fix bike..."

Thought: I now have enough information to organize these.
Action: write_file("./workspace/meetings/notes.txt", "Meeting notes from Monday...")
Observation: File written successfully.

Final Answer: I've organized your files into categories...
```

The model interleaves THINKING with ACTING. Each observation informs the next thought.

---

## Part 2: The Critical Design Decisions

### 1. When Does the Loop Stop?
- Model says "I'm done" (emits a final answer instead of a tool call)
- Maximum iterations reached (safety valve — prevent infinite loops)
- Error threshold exceeded (too many consecutive failures)
- Token/time budget exhausted

### 2. What Goes in the Message History?
Every iteration ADDS to the message list:
- User message (initial)
- Assistant response (tool call or reasoning)
- Tool result
- Assistant response (next step)
- Tool result
- ... growing and growing

**This is the context window problem.** A 4K context fills fast.

### 3. How Do You Handle Context Overflow?
Options (in order of sophistication):
1. **Truncate old messages** — simple but lossy
2. **Summarize** — ask the model to compress history, replace old messages with summary
3. **Sliding window** — keep first message + last N messages
4. **Hierarchical memory** — working memory (recent) + long-term memory (summaries stored externally)

For now: use option 1 or 3. We'll explore better options later.

### 4. What About Errors?
Tool fails → send error message back to model → model should retry or try differently

But small models often:
- Retry the exact same thing (infinite loop)
- Give up too easily
- Hallucinate that the tool succeeded when it didn't

Your loop needs: error counting, retry limits, and possibly explicit "you already tried this" nudges.

---

## Part 3: The Components

```
┌─────────────────────────────────────────────────────────┐
│  AGENT                                                    │
│                                                           │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────┐ │
│  │  Message     │    │   Model      │    │   Tool      │ │
│  │  History     │───►│   Call       │───►│   Router    │ │
│  │             │    │              │    │             │ │
│  │  [user,     │    │  vLLM API    │    │  parse call │ │
│  │   assistant,│    │              │    │  validate   │ │
│  │   tool,     │◄───│  returns     │◄───│  execute    │ │
│  │   assistant,│    │  text/tool   │    │  format     │ │
│  │   ...]      │    │              │    │  result     │ │
│  └─────────────┘    └──────────────┘    └─────────────┘ │
│                                                           │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  Loop Controller                                     │ │
│  │  - max_iterations                                    │ │
│  │  - error_count / max_errors                          │ │
│  │  - stop condition detection                          │ │
│  │  - context window management                         │ │
│  └─────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## Part 4: Predict Exercises

### Exercise 4.1: Step Count
Task: "Read all .txt files in workspace and tell me which one is longest."
Workspace has 5 files.
- Predict: minimum number of model calls needed?
- Predict: minimum number of tool calls needed?
- What if the model calls list_files first? Does that change the count?

### Exercise 4.2: Context Growth
Each tool call adds ~100 tokens (call) + ~200 tokens (result) to history.
Model has 4096 token context. System prompt is 500 tokens. User message is 50 tokens.
- How many tool call rounds before context is full?
- What happens when it fills? Does the agent crash or degrade?

### Exercise 4.3: Error Spiral
Model tries to read "notes.txt" but it's actually "Notes.txt" (case sensitive).
- Predict: will a 3B model figure out the case issue from the error message?
- If not, what happens in your loop?
- How would you design around this?

### Exercise 4.4: The Stopping Problem
Model is asked: "Is there a file called secret.txt in the workspace?"
There isn't.
- How does the model signal "no, there isn't" vs. "I need to look more"?
- What if the model keeps looking in subdirectories endlessly?

---

## Part 5: Hands-On Tasks

### Task 4.1: Build the Minimal Agent Loop

Create `layer4/code/agent.py`:
```python
# Build an agent that:
# 1. Takes a user message
# 2. Has access to your Layer 3 tools (read_file, write_file, list_files)
# 3. Loops: model call → tool execution → model call → ... → final answer
# 4. Stops when: model gives final answer OR max 10 iterations
#
# NO frameworks. Raw Python + requests to vLLM.
#
# Structure:
# - messages list (conversation history)
# - loop with iteration counter
# - tool call detection and routing
# - final answer detection
```

### Task 4.2: Add Error Handling to the Loop

Extend your agent to handle:
1. Invalid JSON from model → retry with a nudge ("Please respond with valid JSON")
2. Tool execution error → send error back, let model retry (max 3 retries per tool)
3. Model calls non-existent tool → tell it what tools are available
4. Model seems stuck (same tool call repeated) → break the loop

### Task 4.3: Context Window Management

1. Add token counting (approximate: 1 token ≈ 4 characters for English)
2. When messages exceed 80% of context window:
   - Summarize old tool results (keep last 3, summarize earlier ones)
   - OR: truncate to system + user + last N messages
3. Test with a task that requires many steps. Does your agent survive?

### Task 4.4: Observability

Add logging so you can SEE what your agent is doing:
```
[Step 1] Model thinking... (342 tokens)
[Step 1] Tool call: list_files("./workspace")
[Step 1] Tool result: ["notes.txt", "todo.txt"] (45 tokens)
[Step 2] Model thinking... (189 tokens)
[Step 2] Tool call: read_file("./workspace/notes.txt")
...
[Step 5] Final answer (234 tokens)
Total: 5 steps, 1847 tokens used, 12.3 seconds
```

### Task 4.5: End-to-End Test

Create a `workspace/` directory with 5-6 text files (notes, lists, ideas).
Give your agent real tasks:
1. "List all files and tell me what each one contains" (multi-step read)
2. "Create a summary.txt that contains a one-line summary of each file" (read + write)
3. "Find all files that mention 'meeting' and combine them into one file" (search + combine)

Does your agent complete them? Where does it struggle?

---

## Part 6: Reflect

1. What's the minimum an agent needs? (answer: a loop, message history, tool execution, stop condition)
2. Where did your 3B model struggle most — tool calling, reasoning, or knowing when to stop?
3. How does context window size limit what an agent can do?
4. What would you do differently with an 8K, 32K, or 128K context model?
5. Can you see now why frameworks exist? What would you want abstracted away?

---

## Key Takeaways
- An agent = a loop around model + tools. That's the whole secret.
- State management (message history) is your biggest practical challenge
- Small models fail at: multi-step planning, error recovery, knowing when to stop
- Observability is essential — you need to see what the agent is doing
- Context window is the fundamental constraint on agent capability

→ Move on to `layer5/` when ready.
