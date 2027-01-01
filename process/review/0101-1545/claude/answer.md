# Research review 0101-1545 (blind reviewer: claude)

## Recommendation

**Settle one way of storing the state for both model families, judged against the exact-state row. Let step 404 be the last test of which unit is lowered or in what order.**

The state store at full width is where the measured content loss sits, on both families. It is also where the project's "method" is not yet one method.

- **The loss is there before anything is lowered.** On the project's own counter task (right lines of 100), the method's cuts cost about 0 to 1 line on Qwen and +0.67 [-0.46, 1.90] on Falcon-H1R (r5193, r5213).
  - On Qwen, coding the 8-bit state at every write costs +3.50 [1.77, 5.27] of about 4.2 lines; with once-in-9 coding +0.70 [-1.41, 2.77] is left (r5190).
  - On Falcon, the state code costs +3.13 [1.00, 5.66] and the KV code +2.00 [0.42, 3.94] (r5239).
- **The two families run different write rules.** Qwen's method codes the state at every write (`RESEARCH.md`, "THE METHOD NOW"). Every Falcon arm codes it once in 9 writes (`mk398.py:2`). The user's 12-31 goal is one method for hybrids in general.
- **The remedies point opposite ways.** On Qwen, stochastic rounding is worse than nearest in KL (1.58 at 8 bit, r4947; gated form killed, r5149), and folding less often helps (2.97 times less KL). On Falcon, with once-in-9 already on, stochastic rounding cut KL to .067 (r4622); step 403 is testing that in answers now.
- **Once-in-9 was refused on Qwen on a thin reading (step 399 d).**
  - The pooled maths-and-puzzle loss is -3.0, with an interval of about [-6.2, 0.2] after the researcher's own correction at 13:06.
  - The 8K .50 comparator was a high draw: 62.0 against a four-sample mean of 60.5.
  - All of the loss is texts that end later, none is wrong answers (r5207). The shift is already there before the first cut: 24 and 9 maths texts had ended under every-write coding, against 11 and 6.
  - Nobody has measured which of the two the exact state resembles. If every-write rounding shortens maths the way added forgetting did, the user's word of 12-29 applies: "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고".

### Cheapest decisive test (about 5 GPU-h, my estimate from step 399 d's run sizes)

Run Qwen on the 8K maths items with nothing lowered and no cap, in one program and slot count as step 399 b, two seeds. Three arms: state coded at every write, once in 9, and exact state.

Read the share ended by the first-cut token and by the target length, and the paired length of texts that all three end.

| Outcome | What it changes |
|---|---|
| Exact sides with once-in-9 | Every-write's maths gain is a rounding artefact. Once-in-9 (published, so no claim) becomes the common base in every arm on both families. This answers the user's 12-31 20:35 question "이건 뭐에 맞춰서 하는게 맞지?" by fidelity. Qwen's start loss closes; what remains is Falcon's rounding (403) and 4-bit KV. |
| Exact sides with every-write | Once-in-9 has a length defect of its own. Owed 82 (matrix rounding against re-coded waiting vectors) becomes the first test, and Falcon's once-in-9 engine needs the same check. |
| Neither clearly | Length cannot judge a state code. Decide by counter content alone and put the write rule to the user with both numbers. |

Then read step 403 and re-measure the method against its best rival once, on counters, under the common store on both models (about 4 runs). The main table has been rebuilt at steps 179, 361, 367/368, 376 and 384, each time because a base setting moved. The write rule is the next such setting, so it should be fixed before another table.

### Against continuing, and the strongest alternative

- **Continuing (i36's branches)** already leads to the state code after 403 and 404. The difference is the exact reference on main items. It has been owed since 12-28 12:0x as "not launched without their word" (`RESEARCH.md` Queue), while the same diagnostic ran freely on counters (399 b) and Falcon (402). Without it, every state-code verdict on main cells is made by endings whose direction against fidelity is unknown.
- **Step 404** can only move endings, since reach is asserted equal (`mk404.py:34`). If it says KEEP, read the "both ended" line before crediting the prices.
- **Strongest unmeasured alternative: hold precision above 8-bit state and 4-bit KV while memory is still free.** This is the method's own delay principle applied to the start. Its ceiling is on file: +3.88 [1.57, 6.44] on Falcon with both exact.
  - The cheapest observation costs no GPU: the byte count of how long a 16-bit state fits under .50, and the by-quarter split of lost lines in the saved rows (exact state against coded, both models).
  - If the loss accrues evenly, a free stretch under half the text returns less than the 1.9 bar, and it is not worth buying.
  - If it is front-loaded, ask the user to lift "state at most 8 bit". Only KV was asked, at 15:18.
- **From the literature:** [ReplaySSM](https://arxiv.org/abs/2610.13778), already in the project's literature records, reports by its abstract that a higher-precision copy for updates with a low-precision copy for output lowers KL. That is the same mechanism, but it costs bytes under a cap.

## Progress

**Six hours (09:45 to 15:45).** Eleven steps were read and four idea rounds decided, each within minutes. The 0101-0945 choice established:

- Delay is the content gain: +2.68 on Qwen, +4.30 on Falcon; the rule is published (Downshift).
- Which unit is lowered earns nothing (r5175, r5165, r5197).
- The loss sits in the starting codes (steps 399, 400, 402).
- The falling state pays on Qwen main cells by reach alone: +0.56 inside the best fixed width's limit (r5228).

Left open: which part of Qwen's write rule costs the lines (owed 82), stochastic rounding in answers (403), interleaving (404), and the exact reference on main items.

**Three days.** 12-29 to 12-31 went to prices and orders, and to rebuilding rivals. 01-01 measured the room and found almost none for any choice.

**Root cause of the stall.** The decision space the work searched (which head, which order, widths 2 to 8) has almost no content leverage at these caps. The large effects are timing, the start codes and endings. The room was measured only on 01-01 (review 0101-0945 already said this; no repeat).

## Records missed, GPU time

- **A promised reading was left out of the reader.** The inside-limit split of step 401 was promised in `mk401.py`, missing from `read401.py`, and found by the partner. "THE FALL IS NEEDED" stood for minutes before becoming "reach alone". One change: the reader fails when a reading named in the frozen file is absent.
- **Cards were kept free three times** (12:28, 12:48, 14:46), about 2 to 3 card-hours, because "the next test is named by its outcome". Outcome-independent owed work existed (owed 2, 43/49/52, 82, 83). One change: keep those launch-ready, as the user asked on 12-30 19:29.
- **`gpu_use.txt`:** 32.3 of 163.2 gs14 card-hours were lost; `k371c.sh` accounts for 9.3 of 50.8. The causes are on file (15:34): kernel launches from Python, half-empty tails, and prompts one at a time (owed 83). Batching is blocked because results depend on slot count (r5204: 55 of 100 texts part).

## Uncertainties

- I did not read question 2 itself; I take it to be the W4 reference row in the Queue.
- I do not know whether the Falcon engine has an every-write path.
- The budget was raised from 1,600 to 1,700 GPU-h at 01:13. I found neither the user's approval nor present use; little is likely left.
- I opened only the abstracts of ReplaySSM and of 2612.02307.

Sources: [ReplaySSM, arXiv 2610.13778](https://arxiv.org/abs/2610.13778), [Compressing Gated DeltaNet States, arXiv 2612.02307](https://arxiv.org/abs/2612.02307)

```review
direction: {next: "Fix one state store for both families, judged against the exact-state row: first the exact reference on Qwen 8K maths (every write, once in 9, exact state; nothing lowered, no cap), then read step 403, then one re-measure of the method against its best rival on counters under the common store. Step 404 is the last order or unit test.", why: "The content loss sits in the full-width state code on both families and the cuts cost about nothing; Qwen and Falcon run different write rules; once-in-9 was refused on later endings with no exact reference to say which rule distorts length.", evidence: "r5190 rule +3.50 [1.77, 5.27], left +0.70; r5239 state +3.13 [1.00, 5.66], KV +2.00; r5193 all steps +1.02 [-0.23, 2.25]; r5213 +0.67 [-0.46, 1.90]; r5207 pooled -3.0, about [-6.2, 0.2] after the 13:06 correction, Og 62.0 against four-sample 60.5, maths ended by first cut 24 and 9 against 11 and 6; r4947 stochastic / nearest 1.58 on Qwen, r4622 .067 on Falcon; mk398.py:2 once in 9 in all Falcon arms; RESEARCH.md Queue 12-28 12:0x reference row not launched", test: "Qwen 8K maths items, two seeds, one program and slot count: share ended by the first-cut token and by target length, and paired length, for every-write, once-in-9 and exact state", cost: "about 5 GPU-h (reviewer's estimate), then about 4 runs for the re-measure", decide: "if exact sides with once-in-9 then once-in-9 is the common base in every arm on both families and question 4 goes to the user answered by fidelity; if exact sides with every-write then owed 82 runs first and Falcon's once-in-9 engine is checked; otherwise decide the rule by counter content and ask the user"}
blockers: []
```
