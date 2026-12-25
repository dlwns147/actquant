# Codex: GO
```text
VERDICT: GO — Whether erasing selected recurrent heads once an answer stabilizes improves natural termination and valid-answer accuracy at equal runtime memory over continuous decay adjustment plus optimized state quantization remains unmeasured (size unknown).

Steps
1. Detect an explicit, complete candidate that survives subsequent reasoning without revision.
2. Identify recurrent heads whose removal causally increases closing probability.
3. At detection, erase their accumulated content once.
4. Allocate remaining state bits to minimize retention loss under a memory budget.
5. Let generation continue freely and verify natural closure, answer format and correctness.

Closest works — full texts opened

Mia & Amini, November 2026
https://arxiv.org/pdf/2611.40077
Eq. 4, “For every recurrent head in every recurrent layer we set” Aₕ ← Aₕ + ln κ.
Already establishes forgetting as a reasoning-length intervention. Doubling decay saves 11.7–18.6% on MATH-500 (§4.3). Permanent, global treatment.

Qin & Shao, December 2026
https://arxiv.org/pdf/2612.29580
Appendix D, Table 11, “fp32, slowest 10% shortened +0.07 [0.00, 0.18] +0.16 [0.07, 0.28]”.
Shortening slow-head memory raises closing log probability on replay. Heads selected by decay, intervention throughout, only 16 responses per model.

Liu et al., December 2026
https://arxiv.org/pdf/2612.12491
Figure 3, “Probe independent answer branches and stop after two consecutive valid normalized answers agree.”
RAPS saves 50.8% of generated tokens on average. Returns the agreed probe answer directly.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
§4.2.3, “Both stages are solved by global dynamic programming”.
Headwise gradient-weighted allocation already exists. Table 1 gives 69.83 versus 63.67 for STEP with identical pure-write windows on 4B. No termination-conditioned erasure.

Koh et al., September 2026
https://arxiv.org/pdf/2609.03633
p.8, “Baseline (α=0) 73.3 16.3 1,252” versus “EAB (α=4) 75.1 3.8 667”.
Exit-token attention bias reduces repeated terminators and answer length after forced exit.

Need and decisive comparison

Hybrid inference operators already pay for excessive thinking. Qin & Shao Table 2 reduces GPU seconds per correct response from 35.2 to 20.3 through improved state storage alone. No evidence establishes an additional benefit from selective erasure.

First compare GGA+PW with and without κ=2 against triggered erasure at equal actual bytes, including buffers. Include RAPS and forced exit plus EAB. Measure GPU seconds per correct formatted answer, spontaneous closure, premature commitment and lost corrections. Random-head and random-time controls isolate causality.

File screening — arXiv IDs unless prefixed. † indicates listing/notes only. No attempted closest PDF failed.

2611.40077 | part | 3,5 continuous global forgetting
2612.29580 | part | 2,3 slow-head intervention and closing replay
2612.12491 | part | 1,5 branch agreement and direct return
2610.39931 | part | 4 global headwise allocation
2609.03633 | part | 5 forced-exit repair
2608.27513 | part | 4 fixed decay-risk channel selection
2609.04434 | part | 3 split-prefill state reset
2026.findings-emnlp.2061† | part | 3 same split-prefill study
2611.12127† | part | 5 rounding-induced excess thinking
2611.21946† | part | 1 commitment drift after candidate
2610.19934† | part | 2,5 steering restores termination
2611.37751† | part | 2,4 termination-sensitive expert precision
2612.11997† | part | 1,5 loop-triggered forced answering
2612.12635† | part | 5 preset forced termination
2606.02011† | part | 1,5 loop rescue
2606.02011v2† | part | 1,5 parseable-answer loop rescue
2607.11317† | part | 1 online repetition alarm
2606.00206† | part | 5 hesitation-token suppression
2609.39801† | part | 5 sensitive-token penalties
2606.25519† | different | 5 prompting controls inflation
2605.05561† | different | 5 prevents premature stopping
2604.10044† | part | 3 repeated KV-tail pruning
2609.38802† | part | 2 residual-coordinate suppression
2601.05693† | different | 1 semantic loop diagnosis
2512.12895† | different | 1 repeated-pattern diagnosis
liquid-antidoom-2026-07† | different | 1 trained repeat prevention
2607.05316† | different | 1 remaining-length prediction
2612.04321† | part | 3 targeted recurrent record deletion
2605.22791† | part | 3 independent erase/write gates
2605.22791v2† | part | 3 same architectural intervention
2612.08134† | part | 3 recurrent-cache clearing
2612.21548† | part | 3 state swaps transfer answers
2612.23920† | part | 3 recurrent-to-attention commitment
2611.07552† | part | 4 heterogeneous state projection
2609.38169† | part | 4 propagated-error allocation
2609.30950† | part | 4 readout Gramian distortion
2612.12939† | part | 4 memory-length-aware pruning
2610.36617† | part | 4 spectral state-rank allocation
2611.38968† | part | 4 joint state/KV error feedback
2611.01864† | different | 4 stochastic rounding
2610.15709† | different | 4 preserves small updates
2610.29545† | different | 4 periodic encoding
2610.15139† | different | 4 scale feedback
NeurIPS2026-LCFM-173810† | different | 4 same scale feedback
2609.39185† | different | 4 dithering
2612.28739† | different | 4 online low-rank rebasing
2612.02307† | part | 4 shared basis and adaptive residual
2611.35589† | part | 4 Fisher rate allocation
2605.08317† | part | 3,4 joint KV eviction and quantization
2605.06675† | part | 4 KV rate-distortion optimum
2510.08525† | part | 2,4 reasoning-sensitive KV heads
2510.01290† | part | 1,4 thought-dependent KV compression
2609.02029† | part | 4 budgeted KV head residency
2609.24298† | part | 4 joint KV bit/rank allocation
OpenReview:Ha1JYBbjAn† | part | 4 per-head KV precision
2605.18475† | part | 4 arbitrary-budget bit optimization
2612.22714† | part | 4 calibrated KV distortion allocation
2609.33477† | different | 3 suffix replay for prefix caching
2608.30310† | different | 3 state reconstruction for prefix reuse
sglang#51531† | different | 5 deployment precision issue
```

# Claude: STOP
```
VERDICT: STOP
The core is published. Detect a stated answer and end thinking, on the same Qwen3.5 hybrid, without touching the recurrent state: DualGate does this. Two more pieces are published as well: recurrent heads made to forget faster so the model closes its own thinking (Forget Faster), and the measured malformed-answer cost of forced </think> with its fix (EAB). No paper measures a loss that a one-time head erase would recover. The erase also frees no state bytes, so it does not serve the memory-allocation goal.

Steps: (1) detect a complete, unrevised answer; (2) rank recurrent heads by their effect on log p(</think>); (3) erase those heads once; (4) keep the other heads under a least-retention-loss bit plan; (5) the model closes by itself and writes a well-formed answer.

Closest works:
- DualGate, arxiv.org/abs/2612.41054 (Dec 2026). On Qwen3.5-9B it does "Inject </think> in place (0 rollback)", "never touching or overwriting the 24 GDN recurrent layers" (§3.1–3.2). Table 2: MATH-500 87.4% vs 86.0% reference with 43.1% fewer tokens; GSM8K 72.1% fewer; AIME 13.8% fewer. Shares steps 1 and 5. It differs at 2–3: it forces the close instead of erasing heads.
- Forget Faster, Think Shorter, arxiv.org/abs/2611.40077 (Nov 2026). "For every recurrent head in every recurrent layer we set Ah ← Ah + ln κ". Thinking falls 12–23% (Table 1), and the effect holds in all but 1 of 54 settings. Shares the mechanism: recurrent memory decides when thinking closes. It differs at 2–3: all heads, always on, no trigger, fp32 state.
- </think> Doesn't Stop Reasoning, arxiv.org/abs/2609.03633 (Sep 2026). Measures the malformed-answer loss after a forced exit: an end-of-think token reappears in the answer phase in 16.3–33.9% of samples. EAB cuts this from 16.3% to 3.8% and raises accuracy from 73.3% to 75.1% (Table 1). Covers step 5. No hybrid model tested.
- To Reason but Not to Stop, arxiv.org/abs/2610.19934 (Oct 2026). Pruned models often fail to stop after the right answer: 41.4% of non-terminating traces already contain it (§3.1). A residual steering vector, added "at every token position", raises the average by 1.3–3.7 points. Decoder-only models.

ids: 2612.29580 part (step 4: bf16 stall; fp32 for the slowest heads; abstract only) | 2610.19934 part (5) | 2609.03633 part (5) | 2612.12635 part (forced terminator) | 2611.37751 part (2: parts active before </think>, on weights) | 2606.00206 part (1) | 2612.11997 part (1, 5) | 2606.02011 part (loop rescue) | 2605.05561 part (5) | 2607.11317 part (1) | 2611.21946 part (1) | 2609.06473 part (5) | 2601.17668 part (early stop) | 2612.08134 part (3: one-time recurrent-state clear) | 2609.04434 part (3: channel reset) | github inside-deltanet part (3: memory wipe cost) | 2606.26472 different (eviction) | 2610.15709 different | 2611.38968 different | 2609.38166 different | 2605.22791 different | 2611.34051 different | 2607.05316 different | 2611.01864 different | 2612.28739 different | 2611.07552 different | 2510.01290 different

Is the need real? Partly. Thinking that goes on after the answer is stated is measured: 39–41% of non-terminating pruned traces contain the answer, and bf16 state causes cap hits. Today people force </think> once an answer is detected (DEER, DualGate), sometimes with EAB, or keep the slow heads in fp32 / use stochastic rounding. On Qwen3.5 the forced close loses nothing measured: accuracy is at or above the reference. The one open gap is that nobody has measured forced-close malformation under a 2–3-bit state. That is a measurement for the existing method, not a reason to build a new one.

Strongest baseline: DualGate or DEER with in-place </think> injection plus EAB, on top of a state that does not stall (fp32 slow heads or stochastic rounding).

Not opened: 2612.10965 (PDF unreadable; seen only in a search listing); LessWrong "termination circuit" (listing only); 2612.29580 (abstract only); the last 35–55% of the HTML text of 2611.40077, 2609.03633 and 2610.19934.
```

