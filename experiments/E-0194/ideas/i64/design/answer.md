**Evidence.** These figures are from the setting's records: Qwen3.5-4B, W4 weights, three tasks, memory cap at .50 of the un-lowered memory.

- **Where the method stands.** The method is the greedy queue, with GGA+PW's state order. It scores 56.7; W4 alone scores 62.7 and nothing lowered scores 62.3 (`facts.md:4`). At equal measured peak it beats PM-KVQ on a 5-bit state by +6.25 [0.75, 11.75] at 8K and +6.50 [0.75, 12.25] at 4K (`question.md:726-727`).
- **How the 6.0 loss splits** (`question.md:728,758`):
  - About 4.2 points lie beyond the method's reach. These are W4-alone right answers whose texts run past the wall where every unit already stands at 2 bit.
  - 1.78 [-1.17, 4.72] lie inside the reach. Against nothing lowered it is 1.06 [-1.44, 3.59].
- **Why the 4.2 is beyond any schedule.** Every schedule that ends at the cap has the same reach (`facts.md:8`). No order or timing of cuts, and no code at equal bytes, can reach those answers.
- **Inside the wall, lowering is nearly free.**
  - Lowering the state costs no answers on any task: 8K -2.50 [-5.50, 0.50], KOR -0.48, counters -0.25 (`question.md:744`).
  - KV never cut, against the method, by the wall: 8K -1.25 [-5.00, 2.50], KOR +2.16 [-0.96, 5.29], open (`question.md:746`).
  - A perfect item-by-item choice among four cut orders gains +0.75 [0.12, 1.50] (`question.md:737`).
- **Extra reach is worth little at the margin.** Of the method's 227 right answers, 1 ends in the last 128 tokens the cap allows (`question.md:718`).
- **Where losses do show with power:** on the counters, content only.
  - KV cuts cost 2.0 [0.6, 3.4] lines.
  - Coding the state at every write costs 3.5 [1.8, 5.3] lines against once in 9 writes. Yet once in 9 loses 7.0 [3.5, 10.5] points on 8K maths and puzzles (`facts.md:7`).
  - The state left at 8 bit with every write is level with the method on the counters (-0.25, `question.md:744`). So once in 9 also beats an 8-bit every-write state there.
- **Literature.** None of the published long-output work on file prices a state cut against a KV cut or predicts how a cut changes text length (`facts.md:12`). KIVI's own abstract (https://arxiv.org/abs/2402.02750) gives the 2-bit K-per-channel / V-per-token form with "2.6× less peak memory". Our memory unit adds g128 scales/zeros, a bf16 window, the state codes and the PW queue (`CHARTER.md:98-100`).

**The quantity every method and failed attempt chooses.** It is the width of each unit at each token (which unit is cut, and when), together with the state write rule (every write, or once in 9). PM-KVQ, GGA+PW, our queue, the four orders and the write-rule splits of steps 443–446 all choose inside it. The angle here closes it.

**Question, then problem.** The provisional question is why HX1017 is best and which heads may forget. Two answers change what the project does:
- **(i) The main-task loss is a reach bound plus a residue inside the noise.** Then no design at equal bytes can move the score beyond about 1.78. Work on the main measure should stop and go where losses are measured with power (counters content).
- **(ii) The 1.78 is a real compression loss.** Texts lengthen under cuts and pass the wall where W4-alone texts end. Then a representation whose error does not lengthen texts has up to 1.78 [upper 4.72] to win.

The proposed comparisons cannot separate these at the present noise:
- **The bar.** M = 2 points, the project's bar of 1.9 to 3 (`question.md:737,750`).
- **The noise.** A paired interval on 800 draws is about ±3 points. Shrinking it to ±1 needs about 9x the draws, roughly 36 GPU-h per arm pair at 1 GPU-h per 200-item draw (`facts.md:13`). Only about 62 GPU-h are left.

**Problem: no defensible gap for a change of design inside the setting on the main measure.** The ceiling is U = 1.78 [-1.17, 4.72] from step 422: W4 alone inside the method's wall, minus the method. It is the most a design that stores nothing fewer per token can return without credit for ending sooner (`user_words.md:442`). Its point estimate is under M, and its interval spans M.

**The measurement that would find a gap.** It is files only, 0 GPU-h, on the saved 8K maths and puzzle texts, four draws, on items where W4 alone ends inside the method's wall. Report two numbers:
1. **The not-ended share.** How much of the 1.78 is "the method did not end" rather than "both ended, the method wrong"? Among ended texts it already looks like the model's own mistakes: 0.0 [-4.0, 4.0] on KOR (`question.md:738`).
2. **The length ratio.** The method / W4-alone length ratio on items both end, beside the nothing-lowered / W4-alone ratio as the draw-to-draw control.

**Hypothesis.** Best supported is (i): the main-task loss is a byte-per-token reach bound, and the inside-reach part is at the noise floor. The evidence: lowering the state costs nothing, uncut KV does not beat the method by the wall, and order oracles give 0.75.

The rival (ii) is lengthening caused by the cuts. It has support: codes change text length (x1.033 once in 9, x1.097 rolling, `question.md:740`), and cuts move attention out of the recent window (E-0193 4b, `tried.md:14`).

- **Cheapest intervention that tells them apart:** the files-only measurement above.
- **Result that kills (i):** the method / W4-alone ratio exceeds the control ratio by more than 1.05, with an interval excluding it, and "did not end" carries at least 1.5 of the 1.78. Then the next cheap step is a forced replay on 8 texts (1.3 GPU-h): the method's cut schedule against the same schedule with exact KV from the first cut, scored by the log-probability of closing. It finds which cut lengthens.

**The separate question on the counters** (0.4 GPU-h, one arm). Is once in 9 better than the exact state there? Fact (b) and step 445 show the gain depends on which 98 heads get it (-3.75 [-5.37, -2.21]).
- **Once in 9 better than exact:** the 3.5 lines are a forgetting effect, not a storage loss. Per the user, it counts only if it is shown to help long outputs in general, with its trade-off (`user_words.md:443-445`). No storage design follows from it.
- **Once in 9 level with exact, above every write:** every-write coding loses content that a storage change could target.

**Idea:** none. The gain is neither measured above M nor supported by a tested cause. The work stops at the two measurements above.

**Needs the user:** a leaner 2-bit container.
- **The idea.** Keep the 2-bit codes and the menu exactly as they are, and cut the bytes stored around them. Share the g128 scales/zeros, or hold them in FP8. Drop the FP8 queue once a head stands at 2 bit; its eight waiting writes are 2,112 of a head's 7,488 B, about 28 % of the 2-bit state (`facts.md:8`). This moves the wall out, the only lever on the 4.2 points beyond reach. If the scales are fp16 (not checked), they are 0.25 of 2.25 bits, about 11 % of the KV payload. The queue is about 1.6 MB of about 63 MB at 8K.
- **The charter line it would lift.** It changes measured bytes per token, so it falls outside "same measured bytes" (`CHARTER.md:27`, G-97) and outside "no widening" (`user_words.md:503`).
- **The cheapest check that it is worth it** (files only). Count W4-alone right answers whose texts end between the wall (about 11,300 tokens at 8K .50, `question.md:743`) and the wall times (1 + saving), e.g. 11,300 to 12,400 for an 11 % saving. Under 2 points of 800 draws means it is not worth asking.
