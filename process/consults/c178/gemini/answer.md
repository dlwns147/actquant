**A. Is Fact 2’s reading right? Strongest hole and cheapest check.**

Fact 2’s reading is mostly right for any fidelity-preserving bitwidth allocator under the current floor. Because every state and KV unit stops at 2 bits with no token dropping, minimum bytes at token $T$ is a fixed function of $T$, so every cut order hits the memory wall at the exact same token $T_{\max}$. Since X at .50 is already within +1.5 / +3.2 / -3.2 points of the .80 arm truncated at $T_{\max}$ (and within +1.0 / +1.5 / -1.2 at .60, all inside the ~5-point half-width), no better cut order or finer unit can buy meaningful gains by preserving the .80 trajectory.

**Strongest hole:** `.80` is not the clean (cap 1.0) ceiling, and aggregate counts can hide two-way churn. At .80, 20% of memory is still lowered (starting from 8-bit state and 4-bit KV), and ~24–33% of texts still hit target length. If those early cuts already lengthen generations or cause loops, `.80` truncated at $T_{\max}$ understates true headroom. Independently, X could lose many clean finishers to quantization-induced rambling while accidentally shortening others.

**Cheapest check:** Run cap 1.0 (nothing lowered) on the same items (1 seed) and count answers finishing by the exact .50 $T_{\max}$ cutoff, plus the paired 2×2 finish table between cap 1.0 and X. If cap 1.0 truncated at $T_{\max}$ stays within ~3 points of X, Fact 2 is airtight.

---

**B. Root cause of remaining misses and what belongs to the joint problem.**

Nearly all remaining misses are **length overflows**, not logit or answer errors (Fact 1: finished texts are 97% right; only 0–2% of misses are wrong answers). They come from two separate walls:
1. **Target-length bloat at .60 and .80 (~24–33% misses):** Texts run past target length even with little compression. Fact 3 (forgetting lifts .50 to 79.0 / 83.8 on N8/N16) shows this is excessive CoT length and over-retention in the base model, not quantization loss.
2. **Hard memory wall at .50 (an extra ~11 / 8 / 3 points lost on N4 / N8 / N16):** Texts die at $T_{\max}$ because every unit bottoms out at 2 bits.

Neither the base model’s target-length bloat nor the fixed 2-bit capacity wall is caused by joint allocation. The part that **genuinely belongs to the joint problem** is the **asymmetry of memory scaling and error persistence** (Fact 4): recurrent state heads occupy constant memory regardless of length, whereas KV grows linearly with tokens; yet rounding damage in the 162 long-memory state heads persists for thousands of tokens (25% still alive 1,536–2,048 tokens later, 80% in the state and only 1% in KV). Cutting a long-memory state head early frees a fixed byte block once while inflicting a long-lived recurrent error, whereas KV cuts free more bytes as the sequence grows and do not trap state error.

---

**C. Contribution—or the one setting change that creates room.**

**No allocation contribution has meaningful room in this exact setting.** By Facts 1–2, X has already saturated the fidelity ceiling under the 2-bit floor (within ±3 points of .80 truncated at $T_{\max}$). Even a principled joint fix for Fact 4—scaling each state head’s price by its measured post-2,048-token persistence tail to protect the 162 long-memory heads—cannot move $T_{\max}$ and can gain at most ~1–3 points here.

**The ONE change of setting (still serving the goal):** Lift "no token dropping" by adding **0-bit eviction of KV token blocks** as the bottom rung below 2-bit inside the same joint allocator (no forgetting, state floor stays 2-bit). This breaks Fact 2’s locked $T_{\max}$ while staying strictly inside dynamic joint memory compression at a fixed cap, and turns Fact 4 into the central joint trade-off: evicting low-price KV blocks (0-bit) versus crushing the 162 persistent long-memory state heads to 2-bit. Inside this setting, the contribution is **persistence-weighted joint pricing**: price every unit (state bit-drop, KV bit-drop, or KV block eviction) by integrated first-order log-prob damage per freed byte, multiplying each state head’s 2,048-token price by its measured Fact-4 decay-tail factor so persistent state heads are spared whenever KV block eviction is cheaper. Nearest published work: **PM-KVQ** (progressive mixed-precision KV quantization) and **H2O / SnapKV / HqeKV** (KV eviction and joint KV eviction+quantization); none jointly prices recurrent-state error persistence against KV eviction in hybrid models.

**Estimated room from the numbers above:** Removing the .50 memory wall unlocks the X(.50) → X(.60/.80) gap: **+11 to +12 points on N4 (64.2 → 75.2–76.2), +8 to +10 on N8 (58.2 → 66.5–68.0), and +2 to +3 on N16 (65.5 → 67.2–68.5)**—about +7 to +8 points average at .50, and larger at tighter caps.

---

**D. First test (< 3 GPU-hours) and kill number.**

On N4 and N8 (200 items, 1 seed, ~2 GPU-hours total):
1. Run cap 1.0 (nothing lowered) and score finishes up to the .50 $T_{\max}$ cutoff to close Fact 2’s hole.
2. At cap .50, run X augmented with 0-bit eviction of lowest-price 128-token KV blocks once KV hits 2 bits, keeping the 162 long-memory state heads at ≥ 4 bits via the persistence-tail multiplier, plus an ablation that evicts KV only after crushing all state heads to 2 bits.

**Kill number:** Kill the direction if the joint eviction + state-protection arm gains **fewer than +5 points over X(.50) averaged across N4 and N8** (less than half the ~10-point memory-wall gap and inside noise), or if accuracy on finished texts falls **below 92%** (from 97%).
