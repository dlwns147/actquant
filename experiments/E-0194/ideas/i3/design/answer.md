## Evidence

The closed decision is **which head to lower next, to which width, at what token, by which damage price**. X and the failed queue-length method V both make this decision. Published gradient prices nearly reproduce X’s ordering. Better timing and text-specific prices offer little measured room (facts.md:9–10,19–20; question.md:337).

The important failure is visible by separating answers obtained before and after X exhausts memory.

| .50 cap | X accuracy | V gain by X’s limit | V gain beyond it | Net gain |
|---|---:|---:|---:|---:|
| 4K | 64.2 | −1.0 | +4.2 | +3.2 |
| 8K | 58.2 | −7.0 | +2.0 | −5.0 |
| 16K | 65.5 | −9.2 | +1.0 | −8.2 |

All differences are percentage points (question.md:368,371–372). At 16K, the loss before X’s limit is −9.2 [−13.8,−4.8]. The forecast favored V. Removing the queue even appeared to improve 8-bit read error (question.md:364).

Huang, Huang and Yin’s [GGA+PW, abstract](https://arxiv.org/abs/2610.39931) reports that adding eight recent pure writes to GGA@4 reduces mean generation length by 32.32% and 36.77% on Qwen3.5-4B and 9B across seven evaluations. They store FP8 vector pairs, propagate them through the recurrent transition and merge expired writes into historical state. This establishes that the queue can materially affect generation. Liu et al.’s [PM-KVQ, abstract](https://arxiv.org/abs/2505.18610) progressively lowers KV block precision to reduce accumulated quantization error. Neither cited result establishes what happens when growing KV consumes the storage protecting recurrent writes near exhaustion.

## Question and gap

Replace the original forgetting question (question.md:3). Added forgetting is excluded (facts.md:3).

**Can the storage protecting recent recurrent writes be surrendered at exhaustion without destroying the ability to answer during the purchased continuation?**

If yes, develop a representation whose protected writes can be retired into growing KV storage. If even an ideal continuation rarely answers correctly, abandon this source of bytes. If ideal continuation succeeds but retiring writes fails, the contribution must preserve the information carried by the retired writes.

At .50, 32–40% of X’s texts exhaust memory. The observed gain from increasing the cap to .60 includes 9.2/8.1/5.1 points earned beyond the old limit (facts.md:23). These are different trajectories and a larger memory allowance. **The upper bound for continuing X using only reclaimed queue bytes is unknown.** V’s measured extra answers establish potential on V’s trajectories only.

The distinction matters for hybrid deployment because recurrent protection occupies fixed storage while the cost of retaining KV grows. Static allocation can suffer the same queue degradation. The specific opportunity here is transferring occupied recurrent storage to KV after an already generated, dynamically allocated prefix. KV alone has no recurrent writes to transfer (facts.md:4,23).

## Hypothesis and decisive measurement

**Hypothesis.** V pays for exposing recent writes to repeated low-bit re-encoding throughout generation. Much of that cost can be avoided by preserving X’s entire prefix. The rival is that recent writes are indispensable precisely during the final continuation, so even a single late surrender destroys most recoverable answers.

For historical state \(H_t\), propagated pending writes \(P_{i,t}\), and recurrent transition \(A_t\), the represented state is

\[
S_t=H_t+\sum_iP_{i,t},\qquad
P_{i,t+1}=A_{t+1}P_{i,t}.
\]

Merging pending writes introduces

\[
e_t=Q_2(H_t+\sum_iP_{i,t})-
       (H_t+\sum_iP_{i,t}).
\]

On fixed subsequent inputs its contribution after \(j\) transitions is \(A_{t+j}\cdots A_{t+1}e_t\), before subsequent rounding. An early merge exposes this error to more transitions and subsequent writes. Whether that matters for natural answers remains unproved (facts.md:10,12–15; [PW mechanism](https://arxiv.org/abs/2610.39931)).

**First test, under three GPU-hours.** Use the 4K .50 X cohort, 200 items × two seeds. Its 143 exhausted texts give a maximum possible gain of 35.75 points (question.md:356). Reproduce their X prefixes exactly, checking sampled tokens and RNG state. At the first failed KV allocation, fork each exhausted text.

1. **Ideal continuation.** Keep PW intact using diagnostic extra memory. Continue for exactly the number of complete KV pages that removing PW would purchase, respecting the original target.
2. **Simple control.** Merge all eight propagated writes once into the current historical state with X’s existing two-bit codec. Release their storage. Continue with immediate writes and unchanged KV, sampling and correction conventions.

Calculate the continuation length from the packed allocator, including alignment and scratch. The nominal queue allowance is \(768\times2112=1,622,016\) bytes against approximately 590,000 bytes per 128 KV tokens. V obtained 384 additional tokens including available slack (facts.md:23; question.md:368). Verify actual capacity before scoring.

Score natural correct answers divided by all 400 trials, retaining X’s previous answers. Bootstrap paired items with both seeds together. Charge prefix reproduction and both branches to the three-hour limit. The recorded packed profile of 100 rows per 124.6 ms suggests feasibility, subject to measured replay throughput (question.md:312).

Set \(M=3\) accuracy points prospectively, comparable to X’s entire measured .50 write-correction gain (question.md:361). Twelve newly correct trials suffice by point estimate. Report paired 95% intervals. The previous 4K continuation estimate had roughly ±2.2 points uncertainty (question.md:368).

- Ideal upper bound below three points retires this storage source for that cohort.
- Simple control lower bound above three points makes late merging the practical baseline.
- Ideal minus control lower bound above three points identifies a defensible representation problem and refutes the claim that early exposure alone explains the loss.
- Otherwise leave unresolved under gap.md:43–50.

The ideal and control scores are unknown. No new codec is justified yet. The earlier whole-queue fold (tried.md:101) repeatedly merges writes every eight tokens. This measurement isolates a single terminal merge and tests whether there is enough remaining value to justify designing its replacement.