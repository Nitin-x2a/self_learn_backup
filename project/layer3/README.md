# Layer 3: Tool Calling

## What You'll Learn
How to give a language model "hands" — the ability to execute real actions. What tool calling actually is under the hood (spoiler: it's just structured text generation). How to design tool schemas, parse outputs, handle failures.

## Prerequisites
- Completed Layer 2 (you can make API calls, understand request/response, streaming)
- Python basics (functions, JSON, file I/O)

---

## Part 1: What Tool Calling Actually Is

### The Illusion
It LOOKS like the model "calls a function." In reality:

```
You send:  "Read the file notes.txt"
           + schema: {"name": "read_file", "params": {"path": "string"}}

Model generates TEXT: {"tool": "read_file", "params": {"path": "notes.txt"}}

YOUR CODE:
  1. Parses that JSON
  2. Actually reads the file
  3. Sends the result back to the model
```

The model NEVER executes anything. It generates structured text that your code interprets.

### Why This Matters
- The model can hallucinate tool calls (call tools that don't exist, wrong params)
- The model can generate malformed JSON (especially smaller/quantized models)
- YOUR code is the safety boundary — you validate, you execute, you handle errors
- The quality of tool calling depends heavily on how you describe tools in the prompt

### How Cloud APIs Do It (OpenAI/Anthropic format)
```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read the contents of a text file",
        "parameters": {
          "type": "object",
          "properties": {
            "path": {"type": "string", "description": "Path to the file"}
          },
          "required": ["path"]
        }
      }
    }
  ]
}
```

The model sees this schema and learns to output tool calls in a structured format.
vLLM supports this same format for models that were trained/finetuned for tool use.

### How It Works With Local Models
Some local models support tool calling natively (Llama 3, Qwen 2.5, Mistral).
Others don't — you can still make it work by:
1. Describing tools in the system prompt
2. Telling the model to output a specific JSON format
3. Parsing that output yourself

Option 2 is less reliable but teaches you more about what's really happening.

---

## Part 2: Designing a Good Tool

### Your First Tool: read_file

```python
def read_file(path: str) -> str:
    """Read a text file and return its contents."""
    try:
        with open(path, 'r') as f:
            return f.read()
    except FileNotFoundError:
        return f"ERROR: File '{path}' not found"
    except PermissionError:
        return f"ERROR: Permission denied for '{path}'"
```

### What Makes a Good Tool Schema?
1. **Clear name** — verb_noun format (read_file, write_file, search_text)
2. **Precise description** — the model uses this to decide WHEN to call it
3. **Constrained parameters** — fewer params = fewer ways to mess up
4. **Explicit error returns** — the model needs to understand failures

### What Makes a BAD Tool?
- Vague description ("does stuff with files")
- Too many parameters (the model will hallucinate values)
- Silent failures (returns empty string instead of error)
- Dangerous by default (a "delete_file" tool with no confirmation)

---

## Part 3: The Tool Execution Cycle

```
┌─────────────────────────────────────────────────┐
│                                                   │
│  1. User message + tool schemas → Model           │
│                                                   │
│  2. Model outputs either:                         │
│     a) Regular text response (no tool needed)     │
│     b) Tool call JSON                             │
│                                                   │
│  3. If tool call:                                 │
│     - Parse JSON                                  │
│     - Validate parameters                         │
│     - Execute function                            │
│     - Send result back to model                   │
│                                                   │
│  4. Model sees tool result, generates response    │
│                                                   │
└─────────────────────────────────────────────────┘
```

This is ONE round of tool use. Layer 4 makes this into a LOOP.

---

## Part 4: Predict Exercises

### Exercise 3.1: Model Behavior
You give a 3B model two tools: `read_file` and `write_file`.
User says: "What's in notes.txt?"
- Predict: will the model call read_file, or just try to answer?
- Predict: what if you DON'T include tool schemas in the prompt?

### Exercise 3.2: Failure Modes
User says: "Read the file at /etc/passwd"
- Your tool CAN read it. Should it? How do you prevent this?
- Where should the safety boundary live: in the model's judgment, or in your code?

### Exercise 3.3: Structured Output Reliability
You ask a 3B quantized model to output JSON: `{"tool": "read_file", "path": "notes.txt"}`
- How often will it produce valid JSON? (ballpark)
- What kinds of malformations will you see?
- How would you make parsing more robust?

### Exercise 3.4: Description Matters
Tool A: `{"name": "read_file", "description": "Read a file"}`
Tool B: `{"name": "read_file", "description": "Read the contents of a plain text file and return them as a string. Use this when the user wants to see what's inside a file."}`
- Which leads to better tool use? Why?
- Is there such a thing as too much description?

---

## Part 5: Hands-On Tasks

### Task 3.1: Build Your First Tool (No Framework)

Create `layer3/code/tools.py`:
```python
# Define 3 tools for plain text file manipulation:
# 1. read_file(path) - read a text file
# 2. write_file(path, content) - write/overwrite a text file
# 3. list_files(directory) - list files in a directory

# Each tool should:
# - Have clear error handling
# - Return strings (the model needs to read the result)
# - Be safe (restrict to a working directory)
```

Implement these. Think about safety — what paths should be allowed?

### Task 3.2: Manual Tool Calling (The Hard Way)

Create `layer3/code/manual_tool_call.py`:
1. Write a system prompt that describes your tools in plain text
2. Tell the model: "When you need to use a tool, respond with EXACTLY this format: `TOOL: tool_name(param1, param2)`"
3. Send a user message: "What files are in the current directory?"
4. Parse the model's response — did it follow the format?
5. Execute the tool, send the result back

This will be messy. That's the point. You're seeing what frameworks hide from you.

### Task 3.3: Structured Tool Calling (The Proper Way)

Create `layer3/code/structured_tool_call.py`:
1. Use vLLM's OpenAI-compatible API with the `tools` parameter
2. Register your 3 tools with proper JSON schemas
3. Send a message that requires a tool
4. Parse the structured tool_call response
5. Execute and return the result

Compare: how much more reliable is this than Task 3.2?

### Task 3.4: Error Recovery

Create test scenarios where things go wrong:
1. Model calls a tool that doesn't exist — what does your code do?
2. Model gives wrong parameter types — what does your code do?
3. Tool execution fails (file not found) — how does the model react to the error message?
4. Model generates invalid JSON — how do you recover?

Write handling code for each case.

### Task 3.5: Safety Boundary

Your tools can read/write files. Implement a safety layer:
1. Restrict all file operations to a `workspace/` directory
2. Reject paths with `..` or absolute paths outside workspace
3. Add a file size limit for writes
4. Test: try to trick your safety layer (path traversal, symlinks, etc.)

---

## Part 6: Reflect

1. What surprised you about how often the model gets tool calls wrong?
2. Where should safety live — in the prompt, in the parsing, or in the tool? (all three, but which is most critical?)
3. Why do you think cloud APIs (Claude, GPT-4) are so much better at tool calling than small local models?
4. What would you need to do to make a 3B model reliable at tool calling?

---

## Key Takeaways
- Tool calling = the model generates structured text, YOUR code executes it
- The model never touches the filesystem/network/anything — you do
- Small models are unreliable at structured output — your code must be defensive
- Tool descriptions are prompt engineering — clarity matters enormously
- Safety is YOUR code's responsibility, never the model's

→ Move on to `layer4/` when ready.
