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
