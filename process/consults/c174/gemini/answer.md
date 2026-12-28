1. Monotonic, time-invariant memory queues treat recurrent state and KV identically, ignoring that KV quantization is irreversible whereas recurrent state precision is *reversible* on every write and shows >5,000× higher KL sensitivity during answer generation than during thinking. Raising the 162 low-bit state heads to 6 bit after `</think>` immediately halts new write error and recovers +17.9 pp on closed-thinking puzzles (90.8% vs. X's 91.3%), proving that reversible state precision can repair phase-specific output corruption without undoing earlier compression.
*Not yet supported:* (i) that funding the 1.2 MB rise via KV cuts under a tight cap preserves the gain without KV collateral damage (the +7.1 pp test only raised where memory already fit); (ii) why early 2-bit cuts shorten math thinking; (iii) generalization beyond `</think>`-delimited tasks.

2. *Label-free measurement:* Run closed-loop KL replays on calibration texts, split into thinking tokens $T_{\text{th}}$ and answer tokens $T_{\text{an}}$. For phase $p \in \{\text{th}, \text{an}\}$ and bitwidth change $b \to b'$, define marginal damage per byte:
$$c_p(u, b \to b') = \frac{\mathbb{E}_{T_p}[\Delta \mathrm{KL}_p(u, b \to b')]}{|\Delta M(u, b \to b')|}$$
For state rises ($b' > b$), $\Delta \mathrm{KL}_{\text{an}}$ is measured on replays initialized from the low-bit state at the $T_{\text{th}} \to T_{\text{an}}$ boundary; for KV cuts, $|\Delta M(u)| \propto L$ (current length).
*Unified queue rule:* When memory is full, lower $u^* = \arg\min_u c_p(u, b_u \to b_u^-)$. Upon entering $T_{\text{an}}$, repeatedly raise state head $s^* = \arg\max_s c_{\text{an}}(s, b_s \to b_s^+)$ whenever free memory $\ge \Delta M_{s^*}$, or $c_{\text{an}}(s^*) > c_{\text{an}}(u^*)$ for the cheapest lowerable unit(s) $u^*$ (typically KV heads) needed to free $\Delta M_{s^*}$; those $u^*$ step down to pay. KV never rises.
*Trigger:* Using `</think>` is legitimate because it is a model-emitted structural control token (like EOS or turn boundaries), not an arbitrary heuristic; without it, a rolling entropy/write-norm shift could trigger repricing, though less cleanly.
*Early 2-bit cut:* **Remains unexplained.** Phase-split KL only lowers the 162 heads when memory fills, never preemptively at token 1; Round 2 confirmed no given-text metric predicts length-shortening cuts.

3. *Nearest published work:* PM-KVQ (monotonic online KV lowering), LoopKV (KL-replay pricing), GGA+PW / STEPQuant (static offline state bitwidths), static joint hybrid budgeting (2611.38968), and reasoning-phase KV compression (evicting thinking KV after `</think>`).
*What stays ours:* Prior precision allocators are static or monotonic. Exploiting **reversibility asymmetry** in hybrid models—raising recurrent state precision mid-generation in one non-monotonic queue funded by irreversible KV cuts via phase-conditioned KL pricing—is ours.

4. *Decisive comparison:* Under fixed caps (8K .50 and .60), compare **XW + KV-funded rise** against **XW with the 162 heads fixed at 3 bit or 4 bit from token 1** (and X + rise). If static 3/4-bit either loses XW's math shortening or still drops puzzles while consuming memory throughout, whereas XW + rise keeps ~90% maths and recovers puzzles, dynamic *upward* precision switching is proven necessary.
*Simple rival that could take it away:* **Static 3-bit on the 162 heads**—if 3-bit still triggers math shortening while avoiding 2-bit answer corruption, the rise is unnecessary. A trivial **1.2 MB reserved headroom** (no KV swap) is a second rival if it captures nearly the same gain.

5. *Forecast (XW + KV-funded rise, maths | puzzles):*
- **8K .60:** **91 | 88** (KV headroom cheaply funds 1.2 MB; near-full recovery).
- **8K .50:** **90 | 82** (tighter cap and 9% unended texts cap recovery, still +12 pp over XW and +8 pp over X).
- **16K .50:** **89 | 84** (longer KV lowers per-head cut cost).

*Kill number:* Kill if puzzles gain **< +8 pp over XW** at 8K .60 (<80) or 8K .50 (<78)—barely beating free-headroom-only (+7.1 pp)—or if maths drops **> 3 pp**.
