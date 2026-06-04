# Layer 5: Multi-Tool Orchestration

## What You'll Learn
Adding real-world tools (Word documents), routing between tools, handling complex multi-step tasks, understanding where bottlenecks actually live in a working system.

## Prerequisites
- Completed Layer 4 (working agent loop with text file tools)
- `pip install python-docx` for Word document support

---

## Part 1: From One Tool to Many

### The Routing Problem
With 3 text tools, the model rarely picks wrong. With 10+ tools, it needs to:
1. Understand WHICH tool fits the task
2. Call them in the RIGHT ORDER
3. Handle dependencies between tool outputs

### Tool Categories for Document Manipulation

**Text File Tools (from Layer 3-4):**
- read_file, write_file, list_files

**Word Document Tools (new):**
- read_docx (extract text from .docx)
- write_docx (create a .docx from text)
- list_headings (extract document structure)
- find_replace_docx (find and replace text in a Word doc)

**Utility Tools:**
- search_in_files (grep-like: find text across multiple files)
- file_info (size, modified date, type)

### The Schema Design Challenge
More tools = more tokens in the system prompt = less room for conversation.
You need to balance: enough description for the model to choose correctly, but not so much that you waste context.

---

## Part 2: Pipeline Thinking

### Sequential Dependencies
"Convert all .txt files in workspace to .docx format"
```
list_files → [for each .txt file] → read_file → write_docx
```
The model needs to plan this sequence. Small models often:
- Try to do it in one step
- Forget files partway through
- Lose track of which files they've processed

### Parallel Independence
"What's in notes.txt and what's in report.docx?"
These could theoretically be done in parallel — but our single-model loop is sequential.
The model does them one at a time. That's fine for local single-user.

### Where Are the Bottlenecks?

```
Time breakdown for an agent task:

├── Model inference (thinking + generating): 60-80% of time
│   ├── Prefill (reading context): grows with conversation length
│   └── Decode (generating response): ~constant per token
├── Tool execution: 5-20% of time
│   ├── File I/O: milliseconds
│   └── Document parsing: tens of milliseconds
└── Overhead (HTTP, JSON parsing): <5% of time
```

**Key insight: The model is almost ALWAYS the bottleneck, not the tools.**

For local agents:
- Making tools faster has almost no impact
- Making the model faster (smaller quant, fewer layers) helps a lot
- Reducing the number of model calls helps most (plan better → fewer steps)

---

## Part 3: Error Handling at Scale

### Cascading Failures
Step 1: list_files → success
Step 2: read_file("notes.txt") → success
Step 3: write_docx("notes.docx", content) → FAILS (library error)
Step 4: model sees error, tries again → FAILS again
Step 5: model gives up, but hasn't processed the other 4 files

Your loop needs:
- Per-tool retry limits
- Ability to skip and continue
- Final report of what succeeded and what failed

### Graceful Degradation
"Convert all files to Word format"
- 4 out of 5 succeed, 1 fails (binary file, can't convert)
- Agent should report partial success, not fail completely

---

## Part 4: Predict Exercises

### Exercise 5.1: Tool Selection
You have 8 tools registered. User says: "Make my notes.txt into a proper Word document with a title."
- Which tools does the model need, in what order?
- Predict: will a 3B model get the sequence right on first try?
- What if you had a 7B model?

### Exercise 5.2: Time Budget
Task requires 8 tool calls. Each model call takes ~2 seconds (prefill + decode). Tool execution is ~50ms.
- Predict total time for the task
- What % is model time vs. tool time?
- If you made tools 10x faster, how much faster is the total task?

### Exercise 5.3: Context Pressure
8 tools × ~150 tokens each for schema = 1200 tokens just for tool descriptions.
4096 token context window.
- How many tokens left for conversation + reasoning?
- How many tool call rounds before context is full?
- What's the tradeoff between number of tools and agent capability?

### Exercise 5.4: The Routing Failure
User says: "Read my document" and you have both `read_file` and `read_docx`.
The file is "report.docx" but the user just said "my document."
- Predict: will the model know to use read_docx?
- What information does it need to make the right choice?
- How would you help the model decide? (hints: file extension, tool descriptions)

---

## Part 5: Hands-On Tasks

### Task 5.1: Add Word Document Tools

Create `layer5/code/docx_tools.py`:
```python
# Implement:
# 1. read_docx(path) → extract all text from a .docx file
# 2. write_docx(path, content, title=None) → create a .docx with content
# 3. list_headings(path) → return document structure (headings)
# 4. find_replace_docx(path, find, replace) → find/replace in a Word doc
#
# Use python-docx library
# Handle errors gracefully
# Restrict to workspace/ directory
```

### Task 5.2: Build a Tool Registry

Instead of hardcoding tools, create a registry:
```python
# layer5/code/tool_registry.py
# 
# A class that:
# 1. Registers tools with name, description, parameters, function
# 2. Generates the tool schema JSON for the API call
# 3. Routes a tool call to the correct function
# 4. Validates parameters before execution
# 5. Handles "tool not found" gracefully
```

### Task 5.3: Upgrade Your Agent

Take your Layer 4 agent and:
1. Replace hardcoded tools with the registry
2. Add all 7-8 tools (text + docx + utility)
3. Add a search_in_files tool (search for text across all files)
4. Test with complex tasks that require multiple tools

### Task 5.4: Bottleneck Measurement

Add timing instrumentation:
1. Time each model call (prefill + decode separately if possible)
2. Time each tool execution
3. Track context window usage over time
4. Print a final report:
```
Task completed in 23.4 seconds
- Model inference: 19.2s (82%)
- Tool execution: 0.8s (3%)
- Overhead: 3.4s (15%)
- Model calls: 8
- Tool calls: 6
- Context used: 3421/4096 tokens (84%)
```

### Task 5.5: Complex End-to-End Tasks

Set up a workspace with mixed files (.txt and .docx). Test:
1. "Convert all .txt files to Word documents with proper formatting"
2. "Find all files that mention 'budget' and create a summary document"
3. "Read report.docx, fix all instances of 'teh' to 'the', and save it"
4. "List all files, tell me which are text and which are Word, and their sizes"

Note where your agent succeeds and where it fails. These failure modes inform Layer 6.

---

## Part 6: Reflect

1. Did adding more tools make the agent better or worse? Why?
2. Where is the actual bottleneck in your system? Did measuring confirm your intuition?
3. How does tool description quality affect routing accuracy?
4. What would change if you were using a 70B model instead of 3B? (think: context window, tool routing accuracy, planning capability)
5. What's missing from your agent that a framework could provide?

---

## Key Takeaways
- More tools = harder routing decisions for the model
- Model inference dominates total time, tools are almost free
- Context window creates a hard ceiling: tool schemas + history must fit
- Tool registry pattern: cleaner code, easier to extend
- You now have a working local agent — and you understand every layer

→ Move on to `layer6/` when ready.
