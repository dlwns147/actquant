# Brief: step 285 driver (kept key rows of a state head, in the real engine)
Goal: replay and later free generation of a queue in which a state head's place is (bits 8 6 4 3 2, kept key rows r = 128 112 96 80 64 48). Today's engine knows (bits, queue length K). Make a NEW set of files (names `*285*`, in experiments/E-0194/code; no existing file edited, read-at-run-time + text replacement as the others do is the house style). `plan285.py` there is mine (the planner), leave it.

What exists (read these first, nothing else unless needed): `k235.sh` (runner of the KL replay of given texts under real queues: `gs14b.sh GPU k235.sh q179c50V_s8` made run r3442; tables with `v` / `l` entries, KL of each row against the reference row in OUT.sx.npz), what it calls (refill235.py, go207.py, joint207.py, state207.py, fuse207.py, kern207.py, verify207.py), `mk243.py` (spec maker of that run: the specs of this step have the same form), `k245.sh` / `go245.py` / `verify245.py` (a copy of the same path in which a head may move to a place that was not allowed before), and `kl284.py` (the reference meaning of kept rows).

## Meaning (must equal kl284.py's `K` forms, i.e. basis < 0)
- Row (key) order of a head: `rk = (diag(qq) * diag(ss)).argsort(desc).argsort()` per head from `out/f/p277_fit.npz` (kl284.py lines with g_qq, g_ss, rk); r rows kept = the key coordinates with rk < r. In the model's own key coordinates, no rotation. Export it once to a small file (`rk285.npz`, int16 [24,32,128]) that the engine and the verifier both read. CHECK which axis of the engine's state is the key axis and that the engine's key coordinates and head order are those of kl284 (layer, head index 32*layer+head).
- After a head went to r rows: state rows of dropped keys are zero, and q and k of that head are multiplied by the 0/1 mask before every later state step (write, queue, erase and read). Everything else of the codec unchanged: same constants (psi, U, w, dither, RSR, write correction of the width).
- At a cut to (b', r'), b' <= b, r' <= r, one or both lower: exact order: finish the queue as X's conversion does, decode, zero the dropped rows, encode at b'. A cut with b' = b and r' < r must also be served (either the conversion path from a width to itself, or in place by setting the scale of the dropped rows to zero so that they decode to exactly 0, the queue's k entries masked too). Say which and why.
- Zero rows must give no NaN / inf and no contribution to column scales or erase denominators.

## Table entry
`{"w": [[bits, rows, [heads]], ..], "l": [KV units as before]}`; `v`, `m`, `s` refused. A head moves at most once a token.

## Ledger (told by the spec, `"by": "page" | "ledger"` in the head)
codes = 16 b r; ledger bytes = 1344 + (B_b - 1344) r / 128 with B = 19008 14912 10816 8768 7488 for 8 6 4 3 2 bit; rest = ledger - codes. page: 256 ceil(codes/256) + 256 ceil(rest/256), + 4 B for each 256 B page. State = 96 + sum over heads (the 8-bit, 128-row head too, in both modes). `ledger` with all rows 128 must be today's bytes exactly. A row may override: `meta.by285` wins over the head's (X's rows are charged by ledger, the new ones by page, in one spec).
The bytes are bookkeeping: the engine may go on storing full heads (a packed store comes later, only if the method lives). Say so in the log line.

## Outputs as in k235
sx.npz with KL against the reference row, records, step file, plus the path (n, head, bits, rows). Verifier `verify285.py`: own formula, never over the cap, every table entry done, dropped rows never come back.

## Smoke
`s285` spec, made by your own mk script from rows of q179c50V_s8.json; short: at most 1,500 new tokens, 8 rows or so.
1. rows with all r = 128 and X's `v` steps rewritten as `w`: tokens given, step records and state equal to the present k235 path at the same rows (bitwise, or say exactly what differs and why);
2. rows with r < 128 at each width, alone, together with a width change, and twice in a row (96 then 64): after every step the dropped rows decode to 0 (max abs = 0), the kept part is finite;
3. a comparison with a plain torch replay of ONE layer of the same definition (mask on q, k, S; codec functions of kl284's `narrow` / `pre` or the engine's own reference codec), relative output error below 1e-3 at a few heads, or the reason why another reference is right.

Runner `k285.sh`: `s285` (smoke, prints `s285 SMOKE PASS`) and `q179c50V_h285_*` (replay specs, files as k235). Later the same driver must also take free-generation specs `q179?50W*`: keep that path open, say what is missing for it.

## Rules
You never start or wait on a GPU run: hand back the exact commands (through `gs14b.sh '{gpu}' k285.sh s285`), I start them. CPU tests under 2 min you run yourself (login node: host python3 3.9 has numpy, no torch, one process; anything heavier hand back). Never read ssh keys, ~/.claude or tokens; never kill or search processes by pattern; no search from the root folder; delete nothing you did not make. Comments: a docstring that says what and why as in the other files, no retelling of code. Hand back: files, why the code is as it is, open issues, the test command with the expected line.
