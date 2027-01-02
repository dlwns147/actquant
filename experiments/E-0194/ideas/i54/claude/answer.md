I've read everything the prompt allows. Here is the answer.

---

## 1. What the user wants

The goal is fixed memory, with the state and the KV cache lowered step by step as the text grows (12-24, 12-26). The contribution is *how* they are lowered together: which state head, or which KV head's K or V, goes next (12-27 17:48, 12-28 06:13). On 12-30 the user named two aims:
- a score plus a search;
- a way to quantize the state while its widths fall.

Limits the user set:
- The method must hold for hybrids in general (12-31).
- Units are single heads: no token positions and no grouping (12-27, 12-29).
- "Does not end" must not be the basis of the score (12-26).
- Accuracy is never an input to the score (12-28 21:44).
- No widening of the setting: widths, caps and tasks stay (01-02 02:10).
- Only progress on those two aims counts (01-02 02:12).
- Designs are settled with Codex and Claude first (01-02 02:13).

Latest requests: try scores outside the KL / JSD / gradient family (01-02 04:24), and explain why there is still no real progress (01-02 15:08).

## 2. Kinds of approach and what the results can say

- **Closeness-family prices (gradient / GGA Eq. 8, KL, JSD)** order the cuts of the present method.
  - Our head order and GGA's order give level answers (steps 423, 426).
  - KL on each plan's own text ranks plans wrongly where answers differ (423).
- **Order and schedule search.** The joint queue, KV-first and the state drop are level over four draws (406).
  - A perfect item-by-item choice among four orders gains +0.75 on content (427).
  - Choosing a score per text is dead (415, 416).
  - Scope limit: only four orders were compared, and 415 had little power (upper end below 3 in only 12 % / 23 % of shuffles). A perfect chooser could still hide up to 6.5 / 3.8 points there.
- **The headline win is reach, not a method of ours.** The method beats PM-KVQ on a 5-bit GGA+PW state by +5.5 [2.5, 8.6] at equal measured peak (420). All of it comes from texts that end before memory runs out; among texts both arms end, the gap is about 0. The user already said this on 12-28 15:50: the rivals use the memory badly.
- **State quantization repairs (aim 2).**
  - Write correction: dropped (410).
  - Keeping the old grid: out (418b).
  - Two more scale fits: bar not met (412).
  - Stochastic rounding: open (403).
  - Rounding once every 9 writes hurts under falling widths, −6.75, and repeats on new seeds (r5424).
  - Leaving the state at 8 bit costs no answers, upper end below 3 (432).
- **Ceilings.**
  - At .60, nothing lowered against the method: −1.17 [−4.08, 1.75]. No score can gain 3 points there (407).
  - At .50, inside the method's own memory limit: W4 alone against the method +1.78 [−1.17, 4.72] (422).
  - KV never cut against cut, on KOR: +2.16 [−0.96, 5.29] (433).
- **Kinds nobody here has run:**
  - Memory shared across requests, as in [SGLang's elastic pool](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/) and Downshift. A files-only check found that sharing the same total memory cuts 0 % of texts, against 28–43 % with a cap per text (pool413b).
  - A non-closeness score built from how the state's updates are lost.
  - A learned predictor of whole-plan quality (user, 12-30). I set it aside: the orders give level answers (406, 427), so it has nothing to learn.

## 3. The problem, its cause, and the rival account

**Why there is no progress.** In this setting, answers are decided by how many tokens fit before memory is full at the lowest widths. Every order reaches that point at the same token, so a score can only act on content before it. That room is at most about 4.7 points at .50 and under 3 at .60. State widths show no cost at all (432). The work kept testing orders and codec repairs where the measured room was below the 3-point bar.

There is a real mechanism that the plan hides. At 4, 3 and 2 bit, rounding every write loses .47 / .62 / .66 of each step's net change in the slow-forgetting heads (431). But in the method's 8K plan at .50, 72 of the 77 slow heads stay at 8 bit until token 6,656, so the loss never reaches answers.

**Rival account:** the tasks cannot see content loss. They reward ending (user, 12-29), yet the counter task does show content effects: a fixed 4-bit state loses content (401), and rounding once every 9 writes keeps the task's program 51 lines longer (429).

## 4. The observation that separates what is still standing

**Exposure test.**
- **Setup:** Qwen3.5-4B, W4, KV at 4 bit, no cap, PW in every arm. Everything except the state widths matches step 432.
- **Arms:**
  - A: every state head at 8 bit.
  - B: the slow tenth (77 heads, half-life ≥ 2,472 tokens) at 3 bit from the first decoded token.
  - C: 77 heads at 3 bit, chosen as the cheapest by the GGA price. Same bytes as B.
- **Items:** maths + puzzles at 8K (200 items × 4 draws), KOR logic (208 × 2), counters (100).
- **Read:** right answers, and right among texts both arms end.

**What ends each line** (M = 3 points):
- A − B upper end below 3: lost updates in slow heads do not reach answers. Aim-2 repairs and a score based on lost updates are closed on these tasks, at any cap.
- A − B at least 3 and B − C at least 3: the lost-update share (ω, measured on the stored state and not a closeness measure) orders heads differently from GGA. That becomes our score.
- A − B at least 3 but B ≈ C: GGA already prices the loss. Aim 2 becomes a codec that keeps the net update. Its ceiling U is A − B itself: the ideal FP32 carry cuts the stored read error to ×.02–.05 (431).

**Cost:** three arms the size of step 432.

If the first case comes out, going on with order tests is not the answer. What remains is reach, and that needs the user's question below.

## 5. Beside it

- **Files only, 0 GPU-h:** the rank agreement between the ω order and the GGA order on the saved state of step 430. If it is above .9, arm C is dropped.
- **Falcon-H1R-7B:** run the same arms if A − B ≥ 3 (generality, 12-31).
- **Before launch:** the design goes to Codex and Claude.
- **Side line:** the kernel work continues.

**Question for the user:** may memory be shared across requests, as serving engines do? The files show sharing removes the memory limit at the same total, a larger effect than any score can have here. You put this off on 12-28 and ruled out widening on 01-02.

---

Requirements:
- 2026-12-24 02:20 "정해진 메모리에서 … 동적으로 최적으로 줄이는": the test stays inside that goal.
- 2026-12-27 17:48 "어떻게 점진적으로 낮추느냐가 이 연구의 기여": B against C tests which heads go down.
- 2026-12-30 20:29 contributions 1 and 2: one test decides both.
- 2027-01-02 04:24 "KL 말고 다른 방향": ω is measured on the stored state, not as closeness of outputs.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 … 휴리스틱": the test also reads right answers among texts both arms end.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법": accuracy is the verdict only.
- 2027-01-02 02:10 "확장하는 형태로 하려는 거지": widths stay in the menu, no cap or task change; sharing is asked, not assumed.
- 2026-12-28 10:46 "나중에 확장할 일이지": shared memory is given up for now and put as a question.
- 2027-01-01 18:03 KOR logic in every main comparison: included.
- 2026-12-29 23:41 no token units: heads only.
- 2026-12-31 02:27 other hybrids: Falcon-H1R repeat if the test passes.
- 2027-01-02 02:13 "너혼자 하니까": the design goes to Codex and Claude before it is built.
- 2027-01-02 15:08 "왜 아직도 … 근본적인 진행이 없는 거지": answered in section 3.
