# E-0184 plan: root cause of no-stop and prompt-constraint loss under state quantization (consult 1221-0720-rootcause, agreed)
Exp 1 (2-4 GPU-h) WHEN + ceiling: ~48 stored histories from E-0176 (DB7/K3 nearest and FP32-state arms; strata: finished, open cap,
loop cap) + E-0178 B2/HX1017 Zebra histories for format. Teacher-force each history to build FP32 and quantized states; at fixed points
(after prefill, before loop onset, after onset, before answer switch; length-matched points for no-loop histories) branch with the SAME
received history and K3 cache, swapping ONLY the GDN state both ways (quant->FP32 rescue, FP32->quant harm); arms: one-shot inject vs
kept FP32 for a short write window. First: reproducibility of an un-intervened branch (decode precision, batch/slot, sampler RNG).
Measure at the branch: log p(</think>), log p(EOS), required key/value token scores, repeat-continuation score, next-token KL; then short
free branches (e.g. 1k tokens) scored for loop onset/escape, correct close, rule compliance; promising branches to the 16,384 cap.
Exp 2 (3-5 GPU-h) WHAT, at the first-divergence layer only: packed-writeback statistics per head (update transfer rate, signed residual
mean, lag correlation, clipping, state/error norms; CPU first if stored). Slow-head group vs matched control group in that layer. Two best
arms on fresh histories, e.g. lost-update-only restore ([Q(s+u)-Q(s)]-u returned) vs order-shuffled error (same mean/size, time order
destroyed); norm-fix arm if a blow-up comes first; reverse injection of the winning component into a clean run. nearest vs quad at same
widths; Weyl only as a blow-up control.
Exp 3 (2-4 GPU-h) prompt rules: non-benchmark paired prompts with independent random JSON keys and end markers, same problem and token
history; transplant the rule-difference FP32 state component (in the Exp 2 GDN group) after prefill or just before read; size-matched
irrelevant component as control; also replace the next attention output jointly to test mismatch.
Stop rules: if full-state swap does not change behavior enough, no head search; if one intervention fixes only one symptom, split the
causes. Effects confirmed on fresh items, paired. Output: which terms enter C_h(b) = E sum_j lambda_j [m_j^ref - m_j^(h,b)]_+^2.
Benchmarks are not used to build anything; E-0176 benchmark histories are used only as stored trajectories for mechanism reads.
