# E-0141 p1 — feasibility oracle (batch 261218-0109-ChTN K1, C-0167): does a 4-entry ring of recent off-subspace writes beat equal-byte permanent key rank in a GDN state?
Basis: gates scouts/261218-0109-ChTN/gate_claude.md (K1 missing fact, cheapest measurement) + gate_codex.md; DEC-1218-f.
Follows: Claude gate K1 "cheapest measurement" verbatim; DEC-1218-f REJECT rule.
Differs: no kernel, no accuracy; fp32 structural comparison only (precision of the stored coordinates is not tested here).
Grounding: process/grounding/k1ring
Analysis: K1 claims the bytes beyond a small fixed key basis are better spent on the most recent off-subspace writes (they
feed both readout and the delta-rule erase of the next writes) than on more permanent rank. The Claude gate argues against
it from measured decay: a 4-entry FIFO keeps 1-a^4 of an off-subspace write's integrated influence, ~13% at the median head
(a = 0.965) and ~0.4% on slow heads (a > 0.999, 9% of heads), so the complement's influence is mostly old, not recent.
Derivation: none — this probe measures the share of readout / erase error the ring removes vs equal-byte rank; the gate's
1-a^4 bound gives the prediction below.
Prediction: ring / static error ratio in 2-8K and 8-16K close to 1 (gain < 1.5x), larger gain only on fast-decay heads
(a < 0.9); open-loop rollout widens the static arm's advantage on slow heads.
Added: none (feasibility oracle; no new arm beyond the gate's (a) and (b)).
Contrast: (a) basis r=16 + 4-entry ring of recent off-subspace writes vs (b) the same basis family at static rank r_b with
equal bytes per head (r_b = 21 if the author's byte accounting in k1 gives 16 + 4 entries = 21 ranks; otherwise the static
rank whose bytes equal (a)'s, stated in the report with the byte count); both vs (c) r=16 alone (floor).
Reference: dense fp32 GDN state S_t, teacher-forced on the recorded tokens (no codec).
Stop if: (b)/(a) byte-weighted readout error AND rollout write error < 1.5x in both 2-8K and 8-16K bands -> stop, write
REJECT evidence; no kernel, no screen.
Executor: sonnet. Budget <= 1 GPU-h on gs15 GPU 3 or 6 only (D-134; check `nvidia-smi --query-compute-apps` first, no
co-location); CPU is fine if faster to write.
Setup check: the recurrence reproduces the model's own GDN state on one layer (max rel. error of o_t vs the model's layer
output < 1e-3 on the first 256 tokens); report it.
Work:
 1. Traces: the 24 p76 non-benchmark traces (gs15 /SSD/actquant_rloop/E-0128/p76/c24_traces.json), bf16 Qwen3.5-4B W4 model
    /SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16. Record per GDN layer/head the gates and inputs (alpha_t, beta_t, k_t,
    v_t, q_t) in one forward per trace (chunked prefill over the recorded tokens is fine).
 2. Basis: per head, top-r eigenvectors of the key second moment from a calibration split (12 traces); evaluate on the other 12
    (then swap; report both). Same basis family for (a), (b), (c).
 3. Representations (fp32): (c) S_hat = U U^T S kept by projecting each write onto U; (b) rank r_b; (a) rank 16 plus a FIFO of
    the last 4 writes' off-subspace parts (k_perp = (I-UU^T)k_t with its value/delta term), each ring entry decaying with the
    head's gates until evicted (eviction drops it). Follow the k1 author's definition in candidates.md K1 where it is exact.
 4. Errors per head, per band 0-2K / 2-8K / 8-16K: ||(S-S_hat)^T q_t|| (readout) and ||(S-S_hat)^T k_t|| (erase), relative to
    ||S^T q_t||, ||S^T k_t||; teacher-forced (S_hat rebuilt from true S's writes) AND open-loop rollout (each representation's
    own erase prediction S_hat^T k_t forms its delta-rule write, as the model would).
 5. Report: byte-weighted means over heads (weights = the head's state bytes, equal here), per band, per layer band
    (0-5, 6-11, 12-17, 18-23), and split by head decay (a < 0.9, 0.9-0.99, 0.99-0.999, > 0.999); ratio (b)/(a) and (c)/(a);
    the ten heads where the ring helps most and least with their decay; check of the 1-a^4 bound against the measured gain.
Write results/probes/p1.md (Korean) + report.md (status line first); answer first; differs/same per comparison. Commit.
Clean temp files.
