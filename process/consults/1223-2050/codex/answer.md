## A. What handover establishes

The two failures have different **times of reversibility**.

By 6,144 tokens, DB7 has already written something that costs HX1017 7.3 points of finishing probability. W5S has written text that HX1017 can continue just as successfully as its own. On open maths prefixes, changing the reader rescues 19.6 points for W5S and only 4.7 for DB7.

This establishes a causal effect of the prefix-generating policy under a common continuation policy. It does not establish that W5S has damaged its recurrent memory. Handover simultaneously reconstructs memory, changes future writes and changes future token selection.

**The strongest rival is late textual damage.** W5S might generate perfectly serviceable prefixes until a late phase when it repeatedly makes poor reasoning decisions. HX1017 takes over before those decisions. Even a completely healthy W5S state at 6,144 is consistent with the table.

Also, equal average recoverability can conceal different populations of helped and harmed prompts.

## B. Work backwards from lost recoverability

Define \(V_H(x)\) as the probability that HX1017 finishes by 16,384 after replaying prefix \(x\). Find where this quantity falls, then inspect what information changed there.

**First experiment — separate inherited memory from future computation.** For each \(P\in\{\mathrm{W5S},\mathrm{DB7}\}\), use its own open maths prefixes at 6,144. Cross the source of recurrent state with the future write rule.

| Recurrent state at switch | Future rule |
|---|---|
| P | P |
| H | P |
| P | H |
| H | H |

Hold KV and convolution history fixed to P throughout the four arms. Transplant decoded recurrent matrices without an extra rounding operation. Use paired fresh sampling randomness. Retain the existing full-replay H handover as a separate control.

Use the existing 296/297 prefixes, two continuations per arm. Approximately **8.4 GPU-hours** conservatively, including batch rounding, before replay overhead. Bootstrap by prompt.

- H state rescues P and P state harms H: inherited recurrent content matters.
- Future rule dominates both rows: the deficit is renewed downstream. A null transplant effect cannot exclude rapidly forgotten memory damage.
- Only H/H rescues: investigate state–update compatibility.
- H/H differs from full replay: KV/conv history contributes or interacts.

**Second experiment — locate the damaging text.** Add H replay handovers at 10,240 and 13,312 for W5S, and 4,096 for DB7, with H sham at all three times. Use all 400 original paths per condition, carrying completed paths forward. One continuation each costs at most **4.2 GPU-hours**, leaving roughly 2.4 for replay and targeted replication.

A late W5S fall supports delayed textual damage. Persistently high recoverability until near deadline supports a continuing inability to exploit available text. DB7's curve locates its earlier loss. Compare paired changes against sham to account for shrinking budget.

Within the implicated intervals, blindly annotate commitments, discharged subgoals, abandoned correct intermediate results and reopened questions. Test whether the reader can recover those specific facts from state before and after the transition. This is where I would start looking for the missing information.

## C. Consequences for width allocation

My leading hypothesis is **failure to maintain the distinction between settled and outstanding work**. Excess forgetting could reopen settled questions in DB7. Excess persistence and weak updating could leave obsolete obligations active in W5S. The latter need never produce explicit re-check cues. This remains speculative.

One term could suffice if it measures **task-progress memory fidelity across ages**. On unlabelled reasoning traces, construct paired probes of whether a previously established fact remains accessible and whether a superseded fact has ceased to control retrieval. Price each width by its marginal effect on those discriminations across reasoning phases, under deployed KV.

The target labels come from the trace itself. Validate against both handover curves and W5E before trusting it. A monotone penalty on forgetting already looks untenable.

## D. Prior work

[Reasoning that Travels: Dissecting How Chain-of-Thought Transfers Across Models](https://arxiv.org/abs/2605.28913) studies increasing prefix lengths with different providers and receivers, including free continuation. [Evaluating Performance Drift from Model Switching in Multi-Turn LLM Systems](https://arxiv.org/abs/2603.03111) explicitly crosses prefix and suffix models.

The distinctive opportunity here is holding weights and written history fixed while independently exchanging recurrent memory and future precision. That can identify where recoverability is lost and whether the information responsible resides in text, inherited memory or subsequent computation. I have not verified a prior paper doing that full separation.