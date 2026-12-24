# Codex: GO
```text
VERDICT: GO — Whether protecting prompt-written recurrent memory reduces redundant verification at matched instruction compliance and reasoning accuracy beyond existing slow-head shortening remains open; size unknown.

METHOD
1. Identify recurrent heads with long memory.
2. Separate the prompt contribution at the generation boundary.
3. At each subsequent write, multiply surviving generated content by 0.95, exempting prompt content from this additional decay.
4. Test whether finished work is revisited less while instructions remain effective.

CLOSEST WORKS — full texts inspected

Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/pdf/2612.29580
Appendix E, Table 16: “fp32, slowest 10% shortened 30.2 −10.7 [−13.3, −8.2] 65.8 +7.5 [5.1, 9.8] 0.87”
Already performs the targeted intervention. Qwen3.5-9B uses 13% fewer tokens and gains 7.5 accuracy points. It scales head decay without separating write provenance.

Forget Faster, Think Shorter (Nov 2026)
https://arxiv.org/html/2611.40077v1
Appendix B, Re-checking: “The models thus maintain a similar density of re-check phrases while their traces get shorter.”
Doubling every recurrent decay rate saves 11.7–18.6% on MATH-500. Shorter traces alone cannot establish the proposed mechanism.

Random Attention (Sep 2026)
https://arxiv.org/pdf/2609.03430
§3: “Protect the question.” §5.1 reports SnapKV gains up to 22.5 points from prompt protection. Already separates prompt and reasoning retention, through discrete KV eviction.

What Attention Recalls and Recurrence Controls (Sep 2026)
https://arxiv.org/pdf/2609.04434
Table 1: “Lang. follow 0.97 0.70 0.01”
Qwen3.5-4B follows language instructions with full, recurrent-only and KV-only memory respectively. Establishes the behavioral stakes through split-prefill ablation.

Unwrite (Dec 2026)
https://arxiv.org/pdf/2612.04321
§3, p. 6: “the counterfactual row is replay, performed while the text is read”
Tracks a separate recurrent contribution for record deletion. It maintains a counterfactual trajectory rather than continuously discounting generated writes.

FILE SCREEN — remaining entries assessed from supplied listings only
arXiv:2611.40077 | part | global decay and reasoning length
arXiv:2612.29580 | part | slow-head shortening, no provenance split
arXiv:2609.03430 | part | protected prompt, random KV retention
arXiv:2609.04434 | part | recurrent instruction control
2026.findings-emnlp.2061 | part | same split-prefill study
arXiv:2612.04321 | part | separately maintained deletion state
github:Jeevash23/inside-deltanet-hybrids | part | imposed recurrent half-life
arXiv:2611.12127 | part | rounding changes reasoning duration
arXiv:2612.00909 | part | shared prompt protection improves tool compliance
arXiv:2604.10044 | part | removes repetitive generated spans
arXiv:2601.05693 | part | diagnoses self-reinforcing reasoning
arXiv:2606.26472 | part | eviction-induced loops and retention
arXiv:2512.07993 | part | selectively skips redundant generated KV
arXiv:2606.00206 | part | suppresses hesitation through logits
arXiv:2611.21946 | part | measures harmful continuation
arXiv:2605.22791v2 | part | separates erase and write gates
arXiv:2605.22791 | part | same architecture
arXiv:2611.32063 | part | fast and integrated recurrent states
arXiv:2610.39931 | part | separate recent-write window
arXiv:2608.27513 | part | allocates precision by decay
arXiv:2612.12939 | part | allocates state by memory length
arXiv:2608.30386 | different | compresses checkpoints
arXiv:2609.33477 | different | suffix replay for prefix reuse
arXiv:2609.33093 | different | localizes retrieval
arXiv:2612.20573 | different | isolates recurrent recall
arXiv:2612.21548 | different | changes memory roles through training
arXiv:2609.38802 | different | suppresses residual coordinates
liquid-antidoom-2026-07 | different | trains against repetition onset
arXiv:2611.38968 | different | repairs quantization errors

NEED AND DECISION
Hybrid-model operators already have effective shortening interventions. The unresolved need is preserving behavioral instructions while eliminating unnecessary verification. No inspected study measures that joint benefit.

Compare first against Table 16’s slowest-10% shortening, then global doubled decay and identical 0.95 decay without protection. Match generated length and account for extra state bytes and latency. Measure instruction compliance, correctness, and semantic re-checks after the first correct solution. Stop if protection brings no benefit at matched cost.

All five cited full texts opened.
```

# Claude: GO
```
VERDICT: GO
What remains open: uniform faster forgetting stops paying above κ=2. Mean accuracy change goes from +4.4 to −1.3 pp at κ=3, and 2B MATH-Dev from 66.5 to 59.0 (Forget Faster, Table 4). Instruction following was never measured, and nobody has tested whether the loss comes from forgetting the prompt. That size is unknown, so it is the first measurement.

Closest works
- arXiv:2611.40077 "Forget Faster, Think Shorter" (2026-11), HTML opened.
  - Shares: more recurrent forgetting gives shorter, more accurate reasoning on Qwen3.5 2B–9B.
  - "For every recurrent head in every recurrent layer we set…" (§3). κ=2 gives 11.7–18.6 % shorter MATH-500 traces with no detected loss.
  - "we did not test whether the edit changes performance on other tasks" (Limitations). Re-check density "barely changed" (§4.2).
  - Differs at the steps of choosing heads and protecting the prompt: all heads, and the edit applies during prefill too.
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12), HTML opened.
  - Shares: the slowest 10 % of heads keep re-checking alive. Shortening their memory gives Qwen3.5-9B −10.7 budget hits, +7.5 accuracy and 0.87× tokens; Qwen3.8-27B gives +3.0 (Appendix E, Table 16).
  - The change runs "throughout prefill and decode" (App. A). §6 only raises the idea of an instruction kept alive or set aside, as a hypothesis.
  - Differs at the prompt/generated split: no such split.
- arXiv:2609.04434 (on file, note only): recurrent-only keeps 70 % language following, KV-only 1 %. So the prompt content in the recurrent state carries instruction following, which supports the need.
- arXiv:2609.03430 / 2612.00909 (on file, notes): in KV eviction, "the prompt is the fragile part". Protecting the system prompt gives +10–22 pp format compliance. This is the same principle in attention, not in recurrent state.

Ids
2611.40077 part – heads are not chosen and the prompt is not protected
2612.29580 part – right heads chosen, prompt not split
inside-deltanet-hybrids part – imposed half-life costs (16 tok keeps 0.82–0.95 of the wipe cost), applied to all content
2609.03430 part – prompt kept, but KV, not state
2612.00909 part – protects prompt bytes, KV
2609.04434 / findings-emnlp.2061 different – evidence of where language following is stored, no intervention
2604.10044 different – loops, attention
2606.00206 different – marker penalty, weights
2512.07993 different – KV redundancy
2605.22791 different – trained erase/write gates
2609.33477 different – prefix replay
2610.19934 different – pruning, stopping
2602.01198 different – trained state-transition reasoning (seen only in a search listing)

Is the need real
Yes, for anyone serving Qwen3.5/3.8 hybrids on long reasoning. Today the options are a κ=2 checkpoint edit, shortening the slowest 10 % of heads, or a token-budget cap with marker penalties. Nobody has checked what these cost in instruction following.

Comparison a plan must include
- Slowest-10 % shortening (2612.29580, Table 16) and uniform κ=2 (2611.40077), at matched tokens.
- Instruction following / format checks plus the κ≥2.25 regime where losses appear.
- An arm that uses the same 5 % loss but includes the prompt, so the gain from protection is isolated.

Caveats
- 5 %/write is a half-life of about 14 tokens, far beyond κ=2. The half-life-16 numbers above suggest a real cost.
- The extra prompt state per chosen head costs bytes, and a memory-allocation goal must charge them.
- The PDF of 2611.40077 would not decode, so I used the HTML. Details for 2612.29580 come from the HTML Appendix E. The other on-file ids were judged from notes only.
```

Sources:
- [Forget Faster, Think Shorter (arXiv:2611.40077)](https://arxiv.org/html/2611.40077)
- [Cannot Forget, Cannot Stop (arXiv:2612.29580)](https://arxiv.org/html/2612.29580)
- [A State-Transition Framework for Efficient LLM Reasoning (arXiv:2602.01198)](https://arxiv.org/html/2602.01198)

