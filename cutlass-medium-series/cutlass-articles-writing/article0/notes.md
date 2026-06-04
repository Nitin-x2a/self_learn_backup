# Article 0 (Bonus) — Notes & TODO

**Sequence:** draft and publish after Part 5 is live. Requires `gemm_f16_sm80.cu` to be in final runnable state.

## Publish Checklist
- [ ] Part 5 published and `gemm_f16_sm80.cu` finalised
- [ ] Verify Karpathy's autoresearch repo name and current interface (last known: viral Mar 6, 2026)
- [ ] Clone repo and understand the interface: what does `train.py` need to expose?
- [ ] Build adapter: thin Python wrapper around `gemm_f16_sm80.cu` that outputs a single scalar (TFLOP/s or kernel time in ms)
- [ ] Run experiment — fixed budget (overnight or N iterations)
- [ ] Capture and save the experiment log (agent's commit history or run log)
- [ ] Identify 2–3 specific examples: one thing the agent found that works, one thing it missed/couldn't explain
- [ ] Draft article (see PLAN.md for structure)
- [ ] Honesty check: if results are thin, report that — don't manufacture drama
- [ ] Editorial pass
- [ ] LinkedIn post (`linkedin.md`) ready to go
- [ ] Medium draft uploaded, tags set, canonical URL set
- [ ] Progress Tracker in PLAN.md updated to ✅

---

## Timing
- **Sequence:** after Part 5 — this is the retrospective payoff, not a news hook
- **Dependency:** `gemm_f16_sm80.cu` must be final and runnable
- **Risk:** if autoresearch repo changes interface or goes stale by then, adapt accordingly

---

## Research TODOs
- [ ] Confirm Karpathy's autoresearch repo URL and interface contract (what does `program.md` control? what metric does it optimize?)
- [ ] Check if autoresearch supports wrapping a compiled binary (not just Python) — if not, design a thin Python wrapper that compiles and runs `bench` and returns one number
- [ ] Note any licence constraints on reproducing results from the repo

---

## Ideas / Angles
- If the agent finds a tile shape improvement: "the agent found `128×128×64` is faster than `128×128×32` on this GPU. It has no idea it's because the larger K-tile amortises the pipeline fill cost…"
- If the agent misses a bank conflict fix: "I added `+1` stride padding — a 2-line change. The agent never tried it, because it wasn't in the mutation space."
- If results are modest: "The agent's mutations are syntactically valid CUDA changes. Bank conflict avoidance requires knowing what a bank is."

## Links to fill in
- [ ] Karpathy autoresearch repo link
- [ ] Part 1 link (fill in when Part 1 publishes)
- [ ] Series landing page / GitHub README link
