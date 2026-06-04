# How to Use This in New Sessions

## Starting a New Session

When you start a fresh Claude session for a layer, open with something like:

```
I'm working through a local agent learning project. I'm on Layer X.
Here's my plan: [paste or reference PLAN.md]
Here's the layer README: [paste or reference layerX/README.md]

I've completed: [what you did]
I'm stuck on / starting: [where you are]
```

## Session Flow Per Layer

1. **Start**: read the README, ask questions if anything is unclear
2. **Predict**: do the predict exercises FIRST (write answers in `layerX/exercises/predictions.md`)
3. **Build**: work through the tasks, ask for hints (not solutions) when stuck
4. **Reflect**: write reflections in `layerX/exercises/reflections.md`
5. **Move on**: only when you can explain the key takeaways in your own words

## Rules for Yourself

- **Don't skip predictions.** The gap between prediction and reality is where learning lives.
- **Write code before asking for help.** Struggle builds understanding.
- **If stuck >20 min on something**, ask — but ask "what should I look at" not "give me the code"
- **Record surprises.** Anything that broke your mental model goes in reflections.
- **Each layer should take 1-3 sessions.** Don't rush.

## File Structure

```
project/
├── PLAN.md              ← overall roadmap
├── SESSION_GUIDE.md     ← this file
├── HARDWARE.md          ← reference: your specific hardware specs
├── layer1/
│   ├── README.md        ← explanation + exercises
│   ├── exercises/       ← your predictions and reflections
│   │   ├── predictions.md
│   │   └── reflections.md
│   └── code/            ← your code for this layer
├── layer2/
│   ├── README.md
│   ├── exercises/
│   └── code/
├── layer3/
│   ├── README.md
│   ├── exercises/
│   └── code/
├── layer4/
│   ├── README.md
│   ├── exercises/
│   └── code/
├── layer5/
│   ├── README.md
│   ├── exercises/
│   └── code/
├── layer6/
│   ├── README.md
│   ├── exercises/
│   └── code/
└── workspace/           ← test files for your agent (created in Layer 3+)
```
