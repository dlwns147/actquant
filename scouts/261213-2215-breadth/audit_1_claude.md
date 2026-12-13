K2 is now a PARK at moderate; my earlier REJECT does not survive. I could not show, from a result on these units, that neither outcome changes the decision Codex names. One cheap measurement on the candidate's own 8 dev items should decide whether the 31 GPU-h run is worth doing.

**Codex's decision, answered directly**

Codex's decision: *"if the attention-read error persists in the fp32 recurrent state, the next joint codec should first protect the KV-read path written into GDN layers before compressing the active state."*

My earlier veto had two parts.

1. **Architecture argument.** I said: "the attention output enters the residual stream, which every later layer reads … No representation can 'preserve the attention output for the recurrent layers' that is not simply a more accurate KV read."
   - This still holds against the wording "protect the KV-read path". In Qwen3.5-4B, 7 of 8 attention layers feed later GDN layers. So protecting that path is the same thing as spending bytes on KV precision.
   - It does not answer the ordering in Codex's decision: KV precision first, state compression second. Nor does it answer the cost model that D-094 now requires. Under "KV and state jointly re-optimized online as output grows", demoting KV at time t costs only the reads after t if read error leaves no trace in the state. If it persists, the cost carries over in the fp32 state. That changes when an online allocator demotes KV and when it releases bytes to compress the state. Both outcomes of K2 would change that model.
2. **"PK already front-loads precision; E-0111 / O-new-1 found no schedule headroom."**
   - Those results cover one-way schedules at one fixed cap (144.83 MB).
   - They never separate past read precision from current KV. That is K2's estimand.
   - They do not cover online reallocation across 60–200 MB caps.

**Is there a cited result on these units?** No.
- E-0082 (the KV-removable tail is about 0 at GGA widths) runs the opposite direction, state error into KV.
- E-0069/E-0070 also run state → KV.
- Today's searches (searches.jsonl 1069–1074, 2026-12-13) found no direct test of KV read error persisting in the state.
- My new search on online KV/state reallocation in hybrids found only static splits: [2611.38968](https://arxiv.org/pdf/2611.38968) divides the budget "per memory type instead of searched jointly", and [TreeWY 2608.20961](https://arxiv.org/pdf/2608.20961) notes the state cannot be rolled back.

So the value-split rule applies: the rating is moderate and my design objections stay.

**Design objections**

1. **The threshold does not match the decision (`still open`).** I raised this before as a secondary point: "WIN needs >= +10 points from one window that is 1/8 of the 8K prefix. That is about 44% of the whole PK–A0 gap of 22.7 points."
   - Under D-094 the decision needs to know what fraction of a read error's effect persists after the read is restored. It does not need a ≥10-point jump from one 1K window.
   - The projected half-widths are about ±7.7–9.9 for the two simultaneous contrasts. A true effect of about +2 to +10 points, which is the range an online cost model cares about, would most likely end inconclusive.
   - A KILL at +10 would retire nothing the allocator uses, because a small persistent term summed over many windows still matters.
   - This is the objection that would still block if the others were fixed.
2. **Not deployable, but not decisive.** The bf16-read branch needs bf16 storage of the 8K context, about 256 MiB, well over the cap. That is acceptable for a reference arm, and the PK follow-up condition is the deployable contrast.

**The fact that decides whether to run**

The poc already includes 8 dev items. On them:
- Take the two branch states at 8,192.
- Carry both forward under common PK KV, forcing the same tokens for about 2K tokens.
- Record the per-layer GDN state difference and the next-token KL against the noise floor of the identical-state reinsertion control.

This is a run/no-run check for feasibility, not a verdict, so it does not conflict with shelving E-0107 for screens. It should cost under 1 GPU-h (projected).

```gate
gate:
- {id: "K2", verdict: PARK, class: moderate, pattern: "", parent: "", missing: "Fact: whether the fp32 GDN state divergence from a 1,024-token bf16-vs-PK read window persists after KV is made common. Cheapest measurement: on the poc's 8 dev items, carry both 8,192-token states forward under common PK KV with forced common tokens for ~2K tokens; record per-layer state difference and next-token KL against the identical-state reinsertion noise floor (<1 GPU-h projected; run/no-run check, not a verdict). If both decay to the floor within a few hundred tokens: the persistence term is ~0, the online allocator stays memoryless and K2 is retired without the 31 GPU-h run. If they persist at a level comparable to the in-window divergence: run the generation test, with WIN/KILL re-registered on the persisting fraction (objection 1).", searched: "2026-12-13 reused: searches.jsonl 1069-1074 (no direct test of KV read error persisting in the state after the read is restored; 2609.04434 cache cross-transplant, 2612.15818, 2612.16389 do not cover it), 959 (2026-12-10, 'no KV→state transport test'). New 2026-12-13 web: 'hybrid Gated DeltaNet decode online reallocation KV cache precision recurrent state memory budget as output grows 2026' -> only static splits (2611.38968 'budget can be divided per memory type'; 2608.20961 TreeWY: state cannot be rolled back); no online KV/state reallocation or persistence test.", nearest: "arXiv:2611.38968 §4.2 (path stated, not tested), §6.6/§8 (protect state first); internal E-0069 done / E-0070 hold / E-0082 done (opposite direction, state→KV; tail ~0 at GGA widths), E-0111 closed kill + O-new-1 (one-way schedules at one fixed cap; no history-vs-current-read separation), 261213-2030 K1 transplant (withdrawn).", shown: "State→KV persistence is measured and negligible at GGA widths. One-way precision schedules at 144.83 MB show no headroom over PK. No result separates past KV-read precision from current KV in a hybrid.", open: "Does a KV-read error written into the fp32 GDN state persist after the KV is made common? This decides whether D-094's online KV/state allocator needs a history term in its KV-demotion cost and whether KV precision is protected before state compression.", reason: "Value split answered. Codex's decision ('first protect the KV-read path written into GDN layers before compressing the active state') is not settled by any result on these units. My architecture argument shows 'protecting the path' equals buying KV precision, but not the ordering or the D-094 online cost model, which persistence changes either way. My E-0111/O-new-1 argument covers one-way schedules at one fixed cap, not history-vs-current separation or online reallocation over 60-200 MB. So the rating is moderate (rule: cannot show neither outcome changes it). Design objections kept: (1) still open, raised earlier as secondary — WIN/KILL at +10 points from one 1/8-prefix window (about 44% of the 22.7-point PK–A0 gap) with projected half-widths of ±7.7–9.9 leaves the decision-relevant range (+2 to +10) inconclusive, and a KILL retires nothing the allocator uses. This alone would still block. (2) The bf16-read arm needs about 256 MiB of bf16 KV, over the cap; acceptable as a reference, not decisive. PARK, not REJECT: one sub-GPU-hour persistence measurement decides whether the generation test can show anything.", contribution: "It would establish whether, in a Gated DeltaNet hybrid, damage from low-bit KV reads is carried forward by an fp32 recurrent state after the reads are restored. That decides whether a hybrid's online KV/state allocator must charge KV demotion for persistent state damage, and whether KV precision is protected before state compression.", repair: "After the persistence measurement: re-register the endpoint on the persisting fraction (paired accuracy gap in the PK follow-up condition with a WIN/KILL band sized to the allocator's decision, about ±3 points, with units sized to reach it) instead of >=+10 points in both conditions. Keep the bf16 follow-up condition as a secondary read.", accept_if: ""}
```

```searches
searches:
- date: "2026-12-13"
  query: "hybrid Gated DeltaNet decode online reallocation KV cache precision recurrent state memory budget as output grows 2026"
  where: "web"
  found: ["arXiv:2611.38968", "arXiv:2608.20961", "arXiv:2609.04098"]
  conclusion: "Only static KV/state precision splits; TreeWY notes the state cannot be rolled back. No online reallocation and no test of KV-read error persisting in the state."
refs:
- id: "arXiv:2608.20961"
  title: "TreeWY: Speculative Verification for Gated DeltaNet Hybrids"
  url: "https://arxiv.org/pdf/2608.20961"
  verified: true
  checked_at: "2026-12-13"
papers: []
```

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids (arXiv:2608.20961)](https://arxiv.org/pdf/2608.20961)
- [Why Gated DeltaNet Survives 4-Bit Quantization (arXiv:2609.04098)](https://arxiv.org/pdf/2609.04098)
