# Facts (with files)
- Criterion (G-80, G-81): a benchmark-free state cost that orders equal-byte plans better than published modelling, then new plans that win at equal bytes; same for KV second. Both UNMET. Incumbent: DP over GGA 2K Eq. 8, Spearman 0.638 on 210 locked 7 MB pairs, 0.90 over a broad plan range.
- User words (G-90): bring modelling from every applicable research field, not only quantization.
- Two cross-field rounds done since: six candidates. Outcomes: recall information loss = weighted readout MSE (irl1); layer epidemic = no threshold on fixed text; stop / continue risk = correct, special case of vsp1, parked; lost-update price = as written Eq. 8 on the quantized trajectory, derivation lup1 running now; late-write effect on earlier keys = not adopted (attainable precision; one exchange bounded at TV 5e-4); persistent V error = already summed by the gradient of a shared value (dispositions.md).
- Every local quadratic state cost tried: 0.48 to 0.68 on the 210 pairs (E-0154 p1). C_w minus Eq. 8 +0.043 [-0.070, +0.126].
- Archive power: 21 plans; smallest rank gain detected 80 % of the time +0.27; >= 0.91 needed to confirm (e153_p4.md).
- The 7 MB gap is a cap-hit gap (312 of 319 pairs >= 80 %); finished answers are equally right (~95 %) under good and bad plans. 48 % [32, 62] of it is capped traces that had stated the right answer (E-0153 p5; a text category, not a cause).
- Protecting layers 10-17 at equal bytes: +17.9 +- 2.2 points on 120 development items (E-0128 p73); which layers keep precision is what both costs misorder.
- Whole-trace teacher-forced NLL ranked cap rates across codecs .77 / .89 / .93 (E-0073).
- One 120-item x 4-seed arm at the 16,384 cap: at most 7.9 M tokens, 0.36 GPU-h at 6,000 tok/s; recorded paired SE 1.7 to 2.5 points. Nine GPU lanes idle.
- KV: E-0151 p1, one document, 15 exchanges around uniform K3V3: 14 are worse than uniform; gradient Spearman 0.55 [0.48, 0.69], DEFECT key form 0.53, full-path quadratic 0.49.
- Ruled out by the user: stride 1, 2-bit-base costs, head groups in state costs / plans, benchmark-defined cost, JSD as a required score, eviction. PI decision (not a user ban): gradient costs as our own cost (DEC-1217-d).
- Process rule: a relation fitted on measured outcomes is a fact and a rival, never the component's model.
Math target: an equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. Open step: no cost carries the decision that fails (finishing by the cap) without benchmark-only information.
