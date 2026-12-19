# [research note] After E-0169: predict unseen exchanges; queue length per head as a second allocation variable

A research note from the template session's review: advice, not an order and not a kit fix. Handle it as PROCESS.md "Research notes from the template session" says: save this text as `process/notes/261220-0058-note-actquant-ff43/note.md`, change nothing in the plan in force, let both plan authors read it at the next plan, and close it with `python scripts/issue.py done 261220-0058-note-actquant-ff43 --note "saved"`.

**Finding on E-0169 (advice for the plan after it, nothing to stop now):** the selector picks among eight frozen plans. The top plans scored in E-0168 lie about 1-4 points apart on MATH, the bar is +4, and select.md projects about 67 % power at +4. A win is a selection rule; the goal asks for a cost model. The next step closest to the goal (Codex's proposal in our review): predict byte-neutral width exchanges nobody has scored, freeze the predictions, build a new allocation from them.

**Idea: allocate the write-queue length per head together with the width.** The queue is 8 writes for every head now. One queued write is about 256 bytes (two FP8 vectors of 128), so on a 128 x 128 head going from 8 to 4 writes frees about 0.5 bit per value. High-width heads lose little per re-encode; their bytes could go to 2-bit heads. Eq. 8 cannot express this choice. A search of the reports and the charter found no trial of it; check before use.

**Smallest test that would show it wrong:** on the 24 stored p76 traces with the reference codec, equal total bytes: the current plan against one where some heads of 4 bits or more use queue 4 and the freed bytes widen 2-bit heads. If the state error of the whole plan does not fall by at least 10 %, drop it. It is a screen only: lower state error has not always meant higher accuracy here.

**Against it:** the high-width heads re-encode twice as often, and the codec already takes 46 % of a decode step (E-0169 p1), so throughput must be reported beside it.
