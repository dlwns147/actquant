# Port of X, N, A, H, I, G to Qwen3.5-9B (step 297): prepared, nothing run on a GPU

Method, codec, menu, caps and rules are the 4B's. The 9B has its own folder tree `R = /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9root`, mounted over the 4B's paths in a 9B job (kjob_9b.sh), so all 4B programs run unedited and a missing 9B file stops the job. No 4B file is written.

## What the configs say (both config.json read)
Same: 32 layers (24 linear attention + 8 full attention), state heads 24 x 32 of 128 x 128, KV heads 8 x 4 of head size 256, vocabulary 248,320, rope, tokenizer (byte-identical file).
Different: hidden 2560 > 4096, MLP 9216 > 12288, output layer not tied, vision tower. None of these enters the state, the KV cache or the ledger.

## Table
| number or file | where in the code | on the 9B |
|---|---|---|
| 768 state heads, 64 KV units, 24 / 8 layers | mk179.py, ledger214.py, joint*.py, price164h.py | same shape: unchanged |
| state head bytes 19,008 / 14,912 / 10,816 / 8,768 / 7,488 (8 / 6 / 4 / 3 / 2 bit); state at 8 bit 14,598,240; KV block of 128 tokens over 64 units 1,114,112 / 851,968 / 589,824; window 4,194,304 | mk179.py c, KV, UB, WIN | same (hand formula, below) |
| caps .50 = 56,746,032, .60 = 68,095,238 bytes a text | mk269b.py | same (same prompts, same bytes) |
| kernels with fixed shapes, compile cache (union180.tar) | kern183.py, attn179k.py, seed180.sh | same shapes; the cache is reused (seen only in the smokes) |
| widths 8 6 4 3 2, KV 4 3 2, cells_all.npz, dither at 2 bit, window 128, random signs, slots 100 | joint187.py, specs | same |
| W4 weights | models/q35_4b_w4awqclipstd_bf16 | exist, parked. Packed file (3.7 GB) copied by `root9b.sh weights`; the 19.3 GB checkpoint is rebuilt on the node by rebuild9b.py |
| packed W4 in the engine | go183.py, refill*.py | started through q9_run.py (exists) by a shell function in run9b.sh |
| row weights w of the state codec | plans/*.pt | exist (q9/calib); put into every plan file by plans9b.py |
| read basis | E-0190/out/basis_all/rsr_table_all.npz | exists (r2077) |
| write correction a b c at 8 bit | out/coef/U8u, U8z | exist without added forgetting; U8z by mk185.const |
| write correction at 6 4 3 2 bit | U{w}u, U{w}z | MISSING: on file only with added forgetting (not our setting). Made by `law6 law4 law3 law2` (q9_gpu.sh law W none), then mk9b.py const |
| write law read by the price | law/U{w}u.jsonl.gain.npz | 8 bit exists; others from the same four runs |
| A2 store (loaded, holds no head in X) | A2.pt, A2_cmp.npz | the 4B's widths with the 9B's constants, composed by width |
| constants of the price program | E-0191/out/coef/P75_const.npz | made by price102.py const in stage smokep |
| 32 price texts of 8,193 tokens | specs r104_0, r104_1 | made (mk9b.py texts): the 9B's own texts on the 4B's prompts, 6 too short ones replaced by the next spare prompt |
| prices of 768 heads and 64 KV units at 1,152 / 4,224 / 6,144 tokens | out/f/p164h_s0_*, p179h_k1_* | MISSING: price271f.py (stages pLO-HI), then mk9b.py prices |
| GGA+PW widths, mean 4 / 5 / 6 bit; G's split at both caps | wid214.json, wid295f.json | made (mk9b.py plans) from the 9B's gradient costs q9/calib |
| specs of the arms and smokes | E-0191/specs | N, A, H, I, G need no price but are written with X by mk9b.py specs, after the prices |
| graders | grade268.py, grade269b.py | grade9b.py points them at R, adds G |
| memory reserved | 100 slots, 22 to 27 GiB on the 4B | not measured on the 9B; 96 GB card |

## Where the procedure is not exactly the 4B's
1. State and KV prices come from ONE run under the common KV code with signs. The 4B's state prices (p164h) had the older KV code as reference.
2. The read basis was fitted on histories written at uniform 4 bit, the 4B's on HX1017's.
3. The 9B's calibration texts were written with BF16 state and KV.
4. 6 of the 32 price prompts differ (n045 n087 n148 n149 n172 n192 > n010 n012 n013 n014 n163 n167).
5. G at .50: no KV width holds the target beside even an all-2-bit state, so G is all 2 bit there, as on the 4B.
Open, the lead's: the log says the 9B laws are not read until the single-head bound (share of write energy) is frozen. run9b.sh writes law numbers to R/E-0194/q9/logs/lawW.none.txt and R/E-0191/logs/smokep.log and does not print them.

## New files (code/)
root9b.sh (tree), rebuild9b.py + marks9b.json (checkpoint on the node), kjob_9b.sh (job), run9b.sh (stages in the container), plans9b.py (plan files), mk9b.py (texts, seed, plans, const, prices, specs, check), grade9b.py. No existing file was edited.

## Checks done on the CPU
- REGRESSION: mk9b.py plans + prices + specs fed with the 4B's own prices and gradient costs gives the 4B's ten spec files of X N A H I at .50 and .60 exactly, the smokes s179a, s179n, s179f exactly, and the widths of G79g4 / g5 / g6 and of G at .60 exactly.
- const fed with the 4B's fits gives U8z U6z U4z U3z U2z exactly, A2 within 1.2e-7.
- Synthetic prices (the 4B's x exp N(0, .7) a unit, exp N(0, .3) a text) with the 9B's texts and costs: X's queue changes in 100 of 100 rows, every spec passes verify179.walk / ledger214.walk; bytes of 79,260 row-tokens equal the hand formula and never pass the cap; against the 4B's specs only price- or plan-made fields differ.
- plans9b.py with torch (gs14, no GPU): from the 4B's U8.pt it gives the 4B's V178w6 / 4 / 3 / 2, A2, G79g4 / 5 / 6 (widths and row weights equal); the 9B's U8.pt has the same structure.
- rebuild9b.py: 2 linears rebuilt by formula equal the parked checkpoint (0 values differ); 400 other tensors of that shard equal the original's.
- grade9b.py on the 4B's outputs: reference gate 100 % ended, 2.80 slips, 72.1 % right; X 63.3 / 70.6 and rivals as in RESEARCH.md. The G line was not exercised.
Not checked: anything that needs the 9B on a GPU, `rebuild9b.py make` as a whole, the job script itself.

## Runs, in order (from rloop/; C=experiments/E-0194/code)
`go() { python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --elsewhere "stack: 9B weights may not be on gs14 (site rule)" --note "step 297 9B $1: ${*:3}" -- env PART=RTXPro6000 QOS=normal bash $C/kjob_9b.sh $1 "bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run9b.sh ${*:3}"; }`

| # | command | GPU-h (estimate) | go on only if |
|---|---|---|---|
| 0 | `bash $C/root9b.sh weights` (host) | 0 | prints "packed W4 there"; quota keeps more than 50 GB free (59 now, 55 after) |
| 1 | `go ref .5 ref`; host `python3 $C/grade9b.py gate` | .4 | ends by itself >= 95 %, recall slips <= 5 a 100 lines (step 268's gate), and >= 60 % right (plan.md); else stop, the task does not serve the 9B |
| 2 | `go law2 1.6 law2`; `go law643 1.2 law6 law4 law3` | 1.4 + 1.0 | all "ok"; then host `python3 $C/mk9b.py const` |
| 3 | `go smokep .5 smokep` | .4 | "BENCH PASS", "p179h_k1_0-1 ok"; read seconds a text and peak GB, reset the hours of 4 |
| 4 | `go pa 1.5 p1-8`; `go pb 1.5 p8-16`; `go pc 1.5 p16-24`; `go pd 1.5 p24-32` | 3 to 5 together | all "ok"; then host `python3 $C/mk9b.py prices specs check` ends in "PASS" |
| 5 | `go smx .6 s179ky`; `go smr 1.2 s179kn s179ka s179kf` | .4 + .8 | four times "SMOKE PASS" |
| 6 | `go x 1.6 q179t69XH q179t69XK`; `go na 1.6 q179t69NH q179t69NK q179t69AH q179t69AK`; `go hi 1.6 q179t69HH q179t69HK q179t69IH q179t69IK`; `go g 1 q179t69GH q179t69GK` | about 5 together | "complete" for each; host `python3 $C/grade9b.py arms` |

Sum about 13 to 15 GPU-h (budget left 54). Steps 1 and 2 may run side by side (2 is lost if 1 fails); 3 needs const, 4 needs 3, 5 and 6 need specs. Parts of one step may run side by side.
Basis of the estimates: 9B laws measured (2 bit 1,550 s a pass, others 314 to 364 s, three passes); 4B arms on L40S 475 to 1,493 s each; the price program 185 s a text for one cut on the 4B, scaled to three cuts and the 9B (6 to 10 min a text, 53 to 60 GB: a guess until step 3).
