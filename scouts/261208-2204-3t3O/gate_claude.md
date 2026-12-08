I reviewed the single candidate, K3. Its question is incremental and I recommend REJECT.

There is no `HISTORY.md` in this folder, and `knowledge/` holds only `claims_index.md`. So the internal comparison relies on the claims index, the experiments index, the theses and the charter. I checked the two papers K3 cites on arXiv.

## K3: "Can recurrent rounding leave a durable error in the attention cache?"

**Nearest published results**
- **StateTier, arXiv:2612.07603.** The paper says error in a running recurrent state "builds up over time, in proportion to a head's memory length." It also proves that a resting state rounded only once has its error "contracted by the recurrence" and bounded per output channel.
- **LatentPort, arXiv:2609.25053.** It already runs a component factorial that transplants translated KV and recurrent/conv state separately in a Qwen-family hybrid (GDN state). Adding the GDN state on top of KV lowers continuation NLL by 0.747 nats/token.

**Nearest internal records**
- E-0049 (win, unaudited): GGA beats uniform at equal state bytes. This experiment is K3's only source.
- E-0050 / C-0146 / G-0165: refuted. GGA's gradient weighting stays.
- C-0145 / G-0164: parked. KV-side wrong-record effects were too rare (6/200).
- T-4's competing accounts (a) and (b) already pose the "state vs KV" question at the allocation level.

**The strongest case against it**

1. **The answer can be worked out from StateTier's theorem plus the design.** At the handoff, both recurrent donors are converted to FP32 and continued exactly. That is StateTier's "resting, rounded once" case, which the paper proves the recurrence contracts. GDN gates also decay, so any difference held in the recurrent donor fades over the 256 scored tokens on each head's memory timescale. KV entries never decay and stay visible to every later query. So K3's own design predicts D > 0 before any data. The rival (D < 0) is the live-memory account, and the handoff removes exactly the ongoing writeback that this account says drives the damage. The only outcome that would surprise anyone is an artifact of mixing two incompatible states in one transplant. Pattern: `strawman-rival`.

2. **The decision has no live alternative.** The proposed consequence is that joint searches must "evaluate the KV each candidate actually produces" and must not reuse one reference cache. No published hybrid method, and no search in this project, scores state-allocation candidates on a shared reference KV. Any end-to-end evaluation of a candidate (teacher-forced loss or a benchmark) already uses that candidate's own KV. If K3 loses, the stated action is "calibrate toward recurrent-state fidelity," which is what GGA already does. Both outcomes leave the search unchanged. Patterns: `cannot-fail` and `measurement-only`.

3. **It is a variant of an existing design.** It is LatentPort's state/KV transplant factorial, with "the 4B model vs the 9B model" replaced by "a GGA-quantized vs uniformly quantized copy of one model." It also inherits T-4 (a) vs (b) without adding a new mechanism. No KV precision varies: KV stays BF16 in every arm. So it says nothing about how to split bits between W, KV and state, which is T-4's actual question. Pattern: `split`.

4. **The effect it explains is small and not established.** E-0049 is unaudited. The late-trace effect is 0.021 nats/token, and it reverses sign from the early-trace effect. K3's first check may well find no lasting advantage, and then nothing is learned.

5. **It conflicts with the current charter.** On a win, it would advance a "benchmark-free search," which was dropped on 12-09. Any follow-up method must "beat grid and knapsack," but on 12-09 the user set related-work baselines for hybrids and kept knapsack and grid for Transformers only.

**What changes if it wins:** "In a hybrid model, the precision gains from rounding the recurrent state persist mainly through the attention KV cache rather than the live state." A reviewer would call this an expected consequence of the gated recurrence's contraction and KV permanence, with no allocation method following from it. **If it loses:** GGA-style state calibration is unchanged.

**Can the test decide?** Only on the sign of D, and that sign is mostly fixed by the design (the FP32 handoff plus gated decay). How many problems are eligible is not recorded, but that does not matter, because the problem is the question's value, not its feasibility.

**Verdict:** REJECT. Class: incremental.

```gate
gate:
- {id: "K3", verdict: REJECT, class: incremental, pattern: "cannot-fail, measurement-only, strawman-rival", parent: "", nearest: "arXiv:2612.07603 (StateTier: rounding a resting state once has its error contracted by the recurrence); arXiv:2609.25053 (LatentPort: state/KV transplant factorial, +0.747 nats from GDN state); E-0049 (unaudited), E-0050/C-0146/G-0165, C-0145/G-0164, T-4 accounts (a)/(b)", reason: "The design converts both recurrent donors to FP32 at the handoff. That is StateTier's rounded-once case, whose error the recurrence contracts, and the gated GDN decay erases state differences while KV entries persist. So D>0 follows by derivation and the live-memory rival is set up to lose. The decision has no live alternative: no published or internal search scores candidates on a shared reference KV, so both outcomes leave the search unchanged (end-to-end evaluation; GGA-style state calibration). It is LatentPort's transplant factorial applied to two quantized copies of one model, with KV fixed at BF16, so it says nothing about W/KV/state bit splits (T-4). The anchor effect (0.021 nats, E-0049) is unaudited and changes sign. The follow-up conflicts with CHARTER 2a 12-09 (benchmark-free dropped; hybrid baselines are related work, not knapsack/grid).", contribution: "Precision gains from rounding the recurrent state in a hybrid model persist mainly through the attention KV cache rather than the live state. This is expected from the contraction of the gated recurrence and the permanence of KV, and no allocation method follows from it."}
```
