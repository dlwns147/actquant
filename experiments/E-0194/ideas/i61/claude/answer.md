**Recommendation:** first find out why the 98 structure heads lose under once-in-9 coding, using saved files and one short replay. Then run one answer test of a head-by-head write rule, with the heads picked without labels. Don't build a selector from half-life or from KL.

**1. What the user wants, and what the results show**

The user counts as progress only a step in contribution 1 (score and search) or contribution 2 (state quantization while widths fall). That step has to come through related work, then the gap, the hypothesis, the solution and the method. The user has ruled out:
- widening the setting (no V below 2 bit, no token positions, no shared memory pool);
- heuristics and grouping;
- accuracy inside a score;
- credit for texts ending sooner, and forced endings.

KOR logic must be in every main comparison, and no turning decision is made alone.

What is established:
- Once in 9 (W9) on every head beats every write (W1) on the counters at .60: +3.71 [1.85, 5.58] lines.
- The same rule loses 7.0 [3.5, 10.5] on 8K maths and puzzles at .50 inside the method, and 3.1 with nothing lowered.
- Slowness is not what decides. Keeping the slowest 77 heads at W1 against 77 random heads gives −1.69 [−3.61, 0.13], and W9 on the slowest 77 alone gives +1.27.
- The 98 structure heads under W9 lose against 98 controls matched by layer and half-life: −3.87 [−6.29, −1.47]. The loss is on lines both arms wrote and in every quarter of the text.
- W9's read error is 0.127 of W1's (step 436). So W9 has less error and, on the main tasks, worse answers.

What the facts leave out or leave open:
- Ch − Cc is one draw, picked after the fact, six arms against one base, and nobody predicted its sign.
- The 98 are mostly first cut late (median token 12,033), so their W9 loss arises at 8 bit. As it stands, a head-by-head rule is a fixed-width codec choice, not yet a method for falling widths.
- No uncompressed counter row at .60 is given for these 100 texts.

**2. Cause: three rival accounts and what separates them**
- **A, short-lag exposure.** The 98 read mostly writes 1 to 8 tokens old. W1 keeps every write exact for exactly 8 tokens. Under W9 a write at lag ℓ ≤ 8 is already rounded with probability ℓ/9. This predicts that, on the 98 heads alone, W9's read error at lags 1 to 8 is above W1's, and that the 98 get more of their read from lags 1 to 8 than Cc does.
- **B, coincident fold jumps.** Every W9 head folds on the same token. This predicts that the first wrong token of a lost line falls at or just after a fold token (position mod 9). It is already weakened: Cc folds in step too and still gained +2.95.
- **C, superseded content kept.** W9 undoes more forgetting (0.450 against 0.329 on the slow tenth at 6 bit). These heads hold key names, and their failure under cuts was broken key names (step 224). This predicts that wrong lines show an earlier value of the same counter, and that the replay's read of superseded records is larger under W9.

C fits the type of error best and A is the cheapest to refute. B is the least supported.

**3. What follows**

*Step 0, no GPU, run as a CPU job on the small grade files.* On the saved step 443 texts (Ch, Cc, Og), measure:
- the share of wrong lines equal to an earlier value of the same counter (tests C);
- the first wrong token's position mod 9 (tests B).

*Step 0b, about 1 GPU-h, calibration texts only, 8 bit, nothing lowered.* For each head, under W1 and W9, measure the read error by lag (1 to 8, and beyond 8) and the read of superseded records. Write the forecasts down beforehand.

*The one test.*
- **Rule:** head h gets W1 if and only if the cause quantity that survived step 0 is larger under W9 than under W1 for that head; every other head gets W9. It is a comparison of two measured numbers, so no threshold is set by hand and the number of heads comes out of the rule.
- **Arms,** all at equal bytes, with the same cuts, driver and KV code:
  - Og (every head W1);
  - Of (every head W9);
  - S (the rule);
  - P (the same number of W1 heads per layer, shuffled, S's heads excluded; this is owed item 108).
- **Cells:**
  - counters at .60 on 100 new texts × 2 draws (about 3.2 GPU-h);
  - 8K maths and puzzles at .50 × 4 draws for S and P (about 8 GPU-h; Og and Of are on file);
  - KOR logic at .50 for S and Og.
  - About 15 of the 67 GPU-h left.
- **Smallest gain that counts (M):** 1.9 lines on the counters, 3 points on the main tasks.
- **Ceiling (U):**
  - Counters: the uncompressed row in step 342 is 53.9, so about 6.9 lines over Og and 3.2 over Of. This is only valid if the texts are the same; if not, U is unknown and the uncompressed row must be run first.
  - Main tasks over Og: the ceiling is the exact state minus W1 with nothing lowered (puzzles +2.9, maths −0.6). The 8-bit-state part inside the method is −0.92 [−4.87, 3.04]. So U over Og is below M.
  - The honest claim is therefore "keeps W9's counter gain without W9's main-task loss": it must beat each uniform rule where the other one wins.
- **Pass:**
  - counters: S − Og ≥ 1.9 with the lower end above 0, and S − P ≥ 1.9;
  - main tasks: S − Of ≥ 3 above 0, and the lower end of S − Og above −3.
- **Kill:**
  - the upper end of S − P is under 1.9 (the count of heads does it, not the selector);
  - or S − Of on the main tasks stays under 3 (the split does not carry W9's main-task loss).
  - Either retires the head-by-head write rule.
- **After a pass:** compute the cause quantity at every width. Contribution 2 exists only if a head's rule must switch when its width falls. Then check Falcon-H1R for generality.
- **After a kill:** run a fresh survey of the remaining gaps in state coding.

**4. What is not to be done now**
- No selector from decay or half-life: Gs, Gr and Gp killed it. The "decay alone" half of owed item 108 has lost its reason; its shuffled control is arm P.
- No selector from KL or single-head KL: W9 has lower KL and read error yet worse main-task answers (steps 299, 377, 436).
- No per-head period search (it failed before as rule371 and sits next to PACE), and no new kernel.
- No main-task state-code arm chasing a win at .50, since U is below M there.
- No rerun of Ch by itself: it would only confirm a set picked after the fact.
- Owed 109 is not needed here, because both sides use the same driver.

The decision that was wrong is the one of 01-02 18:08. It built Gs on "slow heads need every write" (the logic of PACE's Eq. 5), and the data refuted it.

**5. The particular question, and prior work**

The question is slightly off. The real issue is not which heads may be coded once in 9, but whether what decides a head's rule changes as its width falls. Only then is the rule ours under falling widths, rather than a fixed codec choice.

Nearest published work:
- [PACE](https://arxiv.org/pdf/2610.29545) uses one period for all heads.
- [LeapQuant](https://arxiv.org/html/2609.38166) uses a fixed period.
- GGA+PW re-encodes at every write (like W1).
- [2612.29580](https://arxiv.org/abs/2612.29580) and 2609.39185 App. D choose by decay.
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009) reports that scalar decay alone reproduces over 96 % of its chosen widths.
- None of them chooses the write rule per head by what the head reads.

The strongest existing rule, once in a period (Of), is in the test, and PM-KVQ on a GGA+PW state stays the main rival.

For the user: if the claim can only be "no main-task loss plus a counter gain", is that enough for contribution 2, given the counters sit beside the main tasks?

Requirements:
- 2027-01-02 15:57 "근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임": met by three rival causes, then a cause-derived rule, then one test.
- 2027-01-02 02:10 "방법적인 개선으로 해야지 왜 확장하는 형태로": met; the test uses the set widths, caps and tasks only.
- 2026-12-30 20:29 contribution 2, "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": met by requiring the rule to switch with width before it is claimed.
- 2027-01-01 18:03 "아직도 태스크는 수학 퍼즐이 다인가?": met; KOR logic is in the main cells.
- 2026-12-20 G-89 "정답률 자체를 쓰면 벤치마크에 너무 종속적": met; the selector comes from calibration replays and uses no labels.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당": met; the test reads lines both arms wrote, and gains from ending sooner are not credited.
- 2026-12-27 19:33 "계속 뭔가를 묶으려고 하는데": met; a rule for each head by itself.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐": met; no forced answers.
- 2027-01-02 07:37 "로그인 노드 메모리 다써서": met; step 0 runs on grade files in a CPU job.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": met; this is one blind input, and the choice stays with all the models.
