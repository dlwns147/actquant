# E-0187: exact-state free arm on the 634 fresh items (frozen 2026-12-22, before any output)
Question: Q9 has lower forced KL than HX1017+quad but hits the cap more often. Its closing hazard on given texts is near exact; HX's is ~2.6x
exact (step 4). Does the exact state, generating freely, cap like Q9 or less? step2.md planned an EX headroom reference; this runs it on all 634.
Arm EE = FP32 state, no state quantisation (E-0185 dev-verdict action), same W4 weights, KIVI K3, prompts, seeds and cap as the HX / Q9 rows. L40S.
Paired differences over items, bootstrap 10,000 (rng 0), task-pooled as score187fresh; caps and accuracy.
Readings (cap rate):
- FIDELITY_EXPLAINS_CAPS: Q9 - EE CI contains 0 and HX - EE CI hi < 0. Capping is what the exact model does; HX is helped by early closing.
- Q9_ADDS_CAPS: Q9 - EE CI lo > 0. Q9's remaining state error produces caps the exact model does not have; its local hazard on given texts
  misses that, so the trajectory carries it.
- otherwise UNRESOLVED.
Prediction: Q9_ADDS_CAPS (E-0185: exact capped LESS than HX on 350 dev items, -4.3 pp [-8.0, -0.6]).
Not separable here: which head group or which steps produce the caps. Seeds are paired but texts diverge early (median 35 tokens).
