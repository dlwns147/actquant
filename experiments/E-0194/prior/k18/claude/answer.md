```
VERDICT: STOP
Both halves are already published. Bits by "one-write error × memory length" are DAMP Eq. 15 and the Gramian-weighted widths of arXiv:2609.30950. Extra decay on heads whose forgetting was measured is arXiv:2612.29580 App. E. The only new parts are switching the decay off at </think> and running the pair at 2–4 bit. Nobody has shown either has a cost worth fixing: Forget Faster applies its edit through the whole generation and detects no accuracy loss.

Closest works (all opened in full text)
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). App. E: "Memory-stretching arms scale the log decay of the slowest 10% by 1−l … Shortening uses the inverse factor." Table 16: Qwen3.5-9B budget hits −10.7 [−13.3,−8.2], accuracy +7.5, tokens 0.87×. Table 1: keeping the slowest 10% of heads in fp32 removes 88% of bf16's excess budget hits. Shared: picking heads by measured decay for both the precision and the extra forgetting. Differs: only fp32/bf16/fp16 tested. It does not say whether the decay is applied only while thinking.
- Forget Faster, Think Shorter, arxiv.org/abs/2611.40077 (2026-11). §3: "For every recurrent head in every recurrent layer we set A_h ← A_h + ln κ." κ=2 gives 11.7–18.6% shorter MATH-500 thinking "with no detected accuracy loss." Shared: a fixed extra decay. Differs: applied to all heads, not selected ones; fp32 state; no byte cap; stays on for the answer.
- DAMP, arxiv.org/abs/2608.27513 (2026-08). §5.1 Eq. 15: C_u = E[e_{t,u}·(1+Σ_j Π_r a²)], H=256, which is error power × memory length. Uses FP16/INT8 at 9.9 b. Differs: 8–16 bit only; decay left unchanged.
- Low-Bit Recurrent States, arxiv.org/abs/2609.30950 (2026-09). Eqs. 3–4: c_i = Γ̂_i·R̃_i² with Γ̂=1/expm1(2(ŝ+r)), and b_i = b̄+½log₂(c_i/GM(c)) under a layer budget, at 2–6 bit. Differs: excess NLL and RULER only; no generation or thinking length; no forgetting intervention.

Ids from the files
- 2612.29580: same (decay boost on measured heads plus per-head precision)
- 2611.40077: part (fixed extra decay; all heads, not gated by phase)
- 2608.27513: same (the allocation rule)
- 2609.30950: same (allocation at 2–6 bit)
- 2608.30386 DASC: part (decay-horizon compression; seen only in a listing)
- 2612.12939: part (memory-length-aware pruning; seen only in a listing)
- github inside-deltanet-hybrids: part (imposed half-life; not opened)
- 2611.12127, 2604.12374, 2606.15007, sglang#51531: different (they diagnose bf16 RTN and fix it with SR; no allocation)
- 2609.39185, 2610.29545, 2610.15709, 2611.01864, 2610.15139: different (rounding or scale codecs)
- 2611.38968: different (uniform widths with error feedback)
- 2609.04098, 2605.22791: different (no state-storage allocation)
- 2610.19934, 2611.37751, 2606.02011: different (stopping failures under weight compression)

Is the need real?
Yes. Serving engines store the state in bf16 by default, and sglang#51531 measured −7.9 pp on MATH-500 from that. Today people keep the state in fp32, keep the slowest heads in fp32, or use SR. At 2–4 bit they would use Gramian or DAMP widths. The decay edit is one cheap checkpoint change (κ=2) on top. The byte saving from shorter memory follows directly from the published rule: halving the memory length saves about ½ bit per head. That needs arithmetic, not a new method.

If work continues anyway, the first measurement (size unknown) is accuracy with the decay switched off after </think>, compared with leaving it on, at 2–4 bit.

Strongest baseline to compare against
Gramian widths (2609.30950), or DAMP, at the same byte cap, plus the decay shortening from 2612.29580 App. E or κ=2 from 2611.40077, with the state stored in an fp32-scale or SR format.

Notes: I did not open the full text of DASC, 2612.12939 or the GitHub repo. A web search found no work that switches extra decay on only during thinking.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580v1), [2611.40077](https://arxiv.org/html/2611.40077), [2608.27513](https://arxiv.org/html/2608.27513), [2609.30950](https://arxiv.org/html/2609.30950), [2604.07658](https://arxiv.org/pdf/2604.07658), [2605.07755](https://arxiv.org/pdf/2605.07755)
