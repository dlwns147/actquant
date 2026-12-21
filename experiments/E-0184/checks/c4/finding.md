# E-0184 Exp 3: the B2T format loss (missing Zebra solution object) is produced by the ONGOING state writes of the answer phase
Prereg results/exp3/prereg_q.md (sha 98f9459b, amended before any run to add the HX1017 job). Plan B2T under quad (6,997,856 B), br184q.
Stopq arms are the FIXED-decode re-run q3Bf_00..04 (dither-decode bug, see results/d1/finding_d1.md); B2T R0 rows reproduce 240/240 bitwise.
HX arm = q3H R0 rows (B2T history read with HX1017 widths from the prompt; no stopq, unaffected). Scored with code/score_q184.py (tasks99, gs15 CPU;
checked against the stored E-0183 labels). Panel: 32 format-loss items (B2T finished unparsed, HX1017 parsed) + 8 retained items; K = 3; pA = te - 64,
pB = te + 1 (right after </think>). results/exp3/q3_effects.json.
Loss items (n = 32), retention % (finished AND parsed) and rescue vs B2T R0, 95 % CI over items:
 pA: R0 20.8 | Rall 97.9 (+77.1 [67.7, 86.5]) | RB2 89.6 (+68.8 [59.4, 78.1]) | RJ 62.5 (+41.7 [30.2, 52.1]) | RL 60.4 (+39.6 [27.1, 52.1]) | HX 82.3 (+61.5 [49.0, 74.0])
 pB: R0 27.1 | Rall 100  (+72.9 [62.5, 82.3]) | RB2 94.8 (+67.7 [57.3, 77.1]) | RJ 69.8 (+42.7 [32.3, 53.1]) | RL 83.3 (+56.2 [42.7, 67.7]) | HX 96.9 (+69.8 [60.4, 79.2])
 B2T R0 still FINISHES (stopped 83 % at pA, 95 % at pB) but parses only 25-29 % of finished rows: a format failure, not a no-stop failure.
Retained items (n = 8): re-sampled B2T R0 retains only 12.5-25 % (stored single draws were lucky); every stopq arm raises retention (no harm).
Rules: (S) state carries the loss at both points (Rall >= 20 pp, CI excl 0). (G) every group >= 1/3 of Rall with CI excl 0 at both points:
 RB2 (8,11,14,17,20-23: B2T's all-2-bit layers) 89-93 % of Rall; RL (20-23) 51 % at pA, 77 % at pB; RJ (11,12,14) 54 % / 59 %. Groups overlap.
 (W) HX widths over the whole run restore retention (+61.5 / +69.8).
Key reading: stopping quantisation AT THE FIRST ANSWER TOKEN (pB, after the whole thinking phase was generated under B2T) restores retention to 100 %
 (vs 27 %): the format damage is not in the thinking text, the KV, or the accumulated state; it is made by the codec's writes while the answer is
 being written, chiefly in the layers B2T starves (RB2), with the late layers 20-23 mattering more in the answer phase (RL 39.6 -> 56.2).
Predictions: Rall >= 20 at pA (held), smaller at pB (wrong: equal); RB2 >= 1/3 (held); RL >= 1/3 (held); RJ < 1/3 (wrong: 54-59 %).
Scope: benchmark (ZebraLogic) items, development data; the struct non-benchmark prompts confirm format retention separately (not run for B2T).
