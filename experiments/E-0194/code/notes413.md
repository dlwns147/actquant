# Step 413: the page pool of step 276d under joint371 (arm Og) and joint214 (arm H)

Status: CPU tests pass. Nothing has run on a card.

## Files (all new; nothing existing edited)
- `state413.py`   state276d (state and KV in one pool) + three things, below.
- `refill413.py`  refill276.py with state413 in state276's place.
- `k413.sh`       one job = one run. `SPEC_413` pool | `_413d` pool + account by owner | `_413s` pool, cuts one by one | `_413o` present engine.
- `t413.sh`       every on-card test.
- `test413.py`    CPU test (`/login2-data/leesangjun/venvs/tf4cpu/bin/python test413.py`, under 2 min, ends `test413 PASS`).

## Why it is as it is
- The run text is k371.sh's (joint371) or k214.sh's (joint214), printed by their own DRY knobs, with these changes only:
  `refill179kq.py` -> `refill413.py` (H: also kivi358 and `--base refill346.py`, as k361.sh does; ledger368, as k368.sh does), and the output name.
- `noloss`: state276's stand-in for the loss map returns `0.`, and hook365.on calls `.any()` on it. Under 276d no hook365 was present, so it never showed.
- Grouped cuts: cut381 is NOT used. It reads a head's scales as one run of bytes, and in the pool the 2-bit column scales lie apart.
  cut365.cut (the grouped cut that t381 holds cut381 equal to) is patched in memory at two places:
  (a) its full check holds one copy of the region, since all stores are the same bytes (with a copy a store the check reports "bytes of other heads moved");
  (b) after a layer's writes it gives the freed pages back (`st.cut`).
- `E346_ITEMS=64` in pool runs (deployed: 1,024). The pool is allocated once, so a cut's workspace adds directly to the peak.
  Bytes do not depend on the piece size on the CPU (test365 runs at 64); on the card t413 holds 64 against 1,024.
- Torch peak and "largest sum at one step of the rows' ledger bytes" are on the `[state413] ledger:` line.
  The `[pkv179k] memory` line still gives "the 100 largest rows together".

## Checked on the CPU (test413.py)
- Random stores, 5 state stores: present layout = pool one by one = pool grouped, byte for byte (codes, scales, queue of every head; errors, cs, st, arr, pended matrices;
  every 1,024 B of the pool has one owner; freed pages the same in both cut ways).
- Seen as faults: cut365 unpatched, patched without st.cut, patched with a check copy a store.
- The driver texts of joint371 and joint214 compile; state413 is bound before the driver's install().
- `kern276.same()`: still kern183.py with only the new address.
- `bash -n` of both scripts; the run texts differ from the deployed ones only in the lines named above; t413's row choice works on the local copies.

## Not checked
- Anything with a kernel or a card: the pool under kern276 with d371's plain codec, kivi358 + pool, the one-by-one path under d371, mem276d with grouped cuts.
- test413 uses test365's CPU stand-in for the CUDA fit, dithered 2 bit (not d371's plain encode), no KV pages, no claim() of another text's pages.
- The peak itself.

## Open issues
- cut365's full check (events 1 to 3 and every 4th) copies one layer's region of all slots (100 x 540,672 B = 52 MiB) and compares in temporaries of that size.
  It is in Og's torch peak and H has no such thing. The one-by-one path also does this for row 0. `_413d` shows it by owner.
- `[state276]`'s "workspace of a cut" counts one-by-one cuts only; grouped ones are on the `[state413]` line.
- Speed is not comparable: pieces of 64, cut365 instead of cut381.
- Tokens against the recorded runs are told, not gated (they are equal only on the same card type; recorded Og0 ran on an L40S).
- t413 needs the recorded `b/q179r50Og0.jsonl` and `b/q179r50H0.jsonl` on gs14 (it picks its rows by their lengths).
- gs14d.sh brings back only `logs/t413a.log` of the smoke; the legs' files stay on gs14 (`b/s413*`, `logs/s413*`).

## Commands (C = rloop/experiments/E-0194/code; first put the new files on gs14)
    bash $C/gs14d.sh <GPU> t413.sh t413a                              # again: t413b ..
    bash $C/gs14d.sh <GPU> k413.sh q179r50Og0_413 q179r50H0_413       # the measured peak
    bash $C/gs14d.sh <GPU> k413.sh q179r50Og0_413d q179r50H0_413d     # only if the peaks need explaining
Fallback if "Og pool" fails but "Og single" passes: `k413.sh q179r50Og0_413s` in place of `_413`.

## Expected
- t413: `Og pool PASS`, `Og single PASS`, `H pool PASS`, last line `t413a PASS`. Each comparison ends `[cmp276] 8 texts, N tokens: SAME`.
- k413: `<job> complete`; `[cmp276] 200 texts ...: SAME` against the recorded run on an L40S.
- Peaks: not predicted by any measurement of these drivers. The nearest record is step 276d: arm X 14.62, PM-KVQ on GGA+PW 5 bit 14.54 GiB
  (present engine today: 24.87 and 19.33).
