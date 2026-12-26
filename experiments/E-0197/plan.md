# E-0197 plan (frozen 2026-12-26, before any output)
**Question.** At the small cap (60,245,344 B by ledger: 7 MB state + window + KV), 8,192 new tokens, hard maths and puzzles: does lowering KV blocks only when memory is full still beat a static plan with the same strong 2-bit code that spends its spare bytes on BLOCKS?

**Why.** E-0194 step 115: lowered when full (AL) 71.0 enforced, all signed 2 bit (AS) 66.6, static with the last 0 to 3 LAYERS at 3-bit KIVI (AP) 64.4: AL - AP +6.6 [3.2, 10.0]. E-0196 (185 MB, 32,768 tokens, maths, statics by block): +0.4 [-3.1, 4.1] and +1.2 [-2.1, 4.7] enforced. The static family is one of several things that differ (also cap, horizon, items, 4-bit start). Here only the static plan changes; everything else is step 115's.

**Arms** (410 items, seeds, order, batches, state plan HX1017 + own constants, codes and ledger of step 115; one seed). m = most blocks at 3-bit KIVI that fit at prompt + 8,192 tokens (maths 14 to 28, median 28; puzzles 7 to 16, median 14; of 63 to 72):
- PF: the first m blocks at 3 bit (whole prompt in 397 of 410 items, then own tokens), the rest signed 2 bit from the first token.
- PE: the last m blocks at 3 bit, all before signed 2 bit: AL's own final widths, from the start. AL - PE = WHEN a block is lowered AND how it is coded (AL: from its stored 3-bit values with a slope correction; PE: from the exact values; which of the two codings is better is not known).
- On file: AL, AS, AP.

**Differs / same.** AL - PF: which blocks hold 3 bit at each moment, and the second coding; same bytes at the last token (within one block), same cap, same code, state, items, seeds. GPU type and batch are not matched to the file arms bit for bit (gs14 L40S there; L40S or RTX 6000 Ada here): a draw, not a bias.

**Reading** (read197.py), right by 8,192, enforced end at 7,392 first, natural beside it, paired bootstrap:
- DYNAMIC BEATS BOTH: AL - PF and AL - PE each >= 3 points with the 95 % interval above 0. Then 'beats the best static' holds for statics by layer and by block at this cap, one seed; owed: second seed, measured peak, PM-KVQ's own widths, Kitty's FP16 first tokens (2511.18643), MultiAlloc (2610.18642).
- NOT SHOWN: an upper end < 3 in either. Then a prize of 3 points is ruled out against that static AT THIS CAP; it says nothing on tighter caps (the lead's 48 MB test is independent of it).
- OPEN else: second seed of the arms that are open (AL needs one too).
- PF - PE, PF - AS: where spare bytes help; no claim, told beside. Maths, puzzles and 5 to 6 houses apart, no verdict there.
Forecast: AL - PF +3, AL - PE +4, PF - AS +2.

**No method claim**: both the lowering (PM-KVQ 2505.18610) and protecting early tokens (Kitty 2511.18643, IntactKV) are published; prior k1 GO / GO: the comparison at equal bytes is not measured anywhere.
**Limits.** Bytes by ledger, signed blocks fake-quantised in BF16; one cap, one seed, one model.
**Checks first.** CPU test of the driver (ledger, storage, attention against a dense loop); GPU smoke: no 3-bit block = AS's rule bit for bit, all 3 bit = 3 bit everywhere bit for bit, prefix forced = free run, stored blocks and ledger at every token.
**Budget** 12 GPU-h (smoke .4, natural 14 x .25, end rule + enforced 2 x 1.5; margin for slower cards).

## Amended 2026-12-26 after partner p1, before any output
1. Enforced end: p1 found that step 115's forced runs did not repeat their own natural runs (other batch size: 172 of 172 AL maths texts, 51 of 182 AS, 183 of 183 AP differ just before the end). Here every forced run keeps the batch size (padded with copies of its rows) and the kind of card of its natural run and stores 256 steps before the forced answer. AL's forced answers are BUILT AGAIN the same way from its natural texts on file (the same 238 texts, checked), and only these are compared with PF and PE. AS and AP keep their old forced answers: told beside, no verdict.
2. Fidelity (fid197.py), last 128 steps before token 7,392: the enforced verdict is used if every arm repeats its natural run, or its entropy change has 0 inside the interval and no arm differs from another beyond it. Else the natural result is told alone and the enforced one only as 'answers from rebuilt histories'.
3. AL - PE is not timing alone. If AL wins over PE: follow-up PE with AL's own 3 -> 2 coding applied at once (3-bit code, then signed with slope one, when a block is stored); a lead that stays = late lowering; one that goes = the coding rule.
4. Natural runs on L40S or RTX 6000 Ada, as the file arms (AL, AP L40S; AS both).

## Second seed (frozen 2026-12-26 18:35, before any output of it)
Seed 1 read: AL - PF OPEN (+0.5 [-2.7, 3.7] enforced), AL - PE +5.1 [1.5, 8.8]. As planned, the open pair gets a second sampling seed (seed + 1,000,003): QF = PF, QL = AL; same specs otherwise, natural size and card for the forced runs, exact replay required. Reading read197b.py: mean of the two seeds inside an item, enforced first: >= 3 points and interval above 0 = DYNAMIC BEATS THE STATIC PREFIX; upper end < 3 = NOT SHOWN, 3 points ruled out at this cap; else OPEN and the line ends there (no third seed). PE is not repeated: it is no strong rival. Forecast +1. Budget 24 (natural 14 x .3, enforced about 9 x .35, grades).

## Cause: why do the first blocks earn more than the last ones at the same bytes? (frozen 2026-12-26 18:45, before any output of HP; intervention proposed by partner p5)
PF and PE differ in two things on the prompt: how it is READ (its own attention, which also sets the recurrent state and the first token) and what stays STORED of it; and in which own tokens are held at 3 bit. Arm HP = PF's reading, PE's storage: 210 puzzles, seed 1, same bytes as PE (during the prompt memory is not full, so it is a real plan). Maths prompts have a median of 0 blocks: not used.
Checks: reading at 0 blocks = plain rule, stored and read alike = plain prefix, both bit for bit; stored widths = PE's ledger at every token; first tokens against PF and PE reported.
Reading (read197c.py), share = (HP - PE) / (PF - PE), natural first (PF - PE +12.9 [6.2, 19.5]; enforced +6.2 [1.9, 11.0] is told beside, too small to split well): READING THE PROMPT WELL IS ENOUGH if HP - PE has its interval above 0 and share >= .7; NOT ENOUGH if the upper end of HP - PE is under half of PF - PE; else BOTH OR OPEN.
Then: enough -> the prompt should be read precisely and may be stored at 2 bit: its bytes are free for other uses; not enough -> arm with the prompt's blocks stored at 3 bit and the rest of the spare on the last blocks (13 puzzles can afford only 7 of 8 prompt blocks: there it equals PF). Forecast share .3. One seed, batches of 52 to 53 (PF, PE: 58 to 59): a draw. Cost about 2.5 GPU-h inside the 24.
