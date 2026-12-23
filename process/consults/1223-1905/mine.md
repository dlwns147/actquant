MY POSITION (before Codex; not shown to it) - how to find the ROOT cause, backwards from the outcome
So far we went forward: write error -> size / gain / law -> finishing. Every step names a candidate and tests it. Turn it round, from the lost answer to the bit:
 1. WHERE in a text is it lost? Value V(t) = P(finish correctly within the cap | prefix t), estimated by exact-state rollouts from prefixes of the plans' own unfinished texts. A few steps where V falls = the decisive steps; a slow fall everywhere = no single step.
 2. WHAT tokens there? At a drop: did the plan's state choose the bad continuation where the exact state would not (KL and rollout value of both continuations)?
 3. WHICH state? At the drop only, replace the state of head groups by the exact state; the smallest set that restores the good continuation.
 4. WHAT content? Date the content that set carried (writes of the last 64, 64-512, older), and what text it came from (intermediate result, plan of the solution, abandoned branch).
 5. Test forward: protect only this content class; predict on held-out plans.
Cost of 1: 24 texts x 16 prefixes x 8 rollouts x ~6k tokens = 18 M tokens, ~2-3 GPU-h at 2.5k tok/s.
Rival: no localised loss, a diffuse drift; then the law / rate route is the right one. Risk: V(t) by exact rollouts misses that the plan would lose again later (needs plan rollouts beside).
Prior near: Thought Anchors 2506.19143, critical tokens 2411.19943 (rollout value of steps); not on state quantization as far as I know (unchecked).
