1. **No demonstrated method contribution at head level remains.** X establishes the value of making state bytes available to KV under a tight cap. It does not establish that its particular damage ranking matters. The missing control is a crude, label-free joint queue with the same codec, legal widths and eventual reach. The fixed 5-bit rival cannot supply that control. I would retain X as a baseline and stop refining independent head prices.

2. **My one bet is that KV permanently records transient recurrent quantization errors.** A state cut perturbs the hidden vectors from which subsequent attention layers write K and V. Even after the recurrent perturbation decays, those entries remain available for retrieval. Later KV quantization acts on already displaced vectors. Rounding can erase or amplify the displacement, and attention can bring it back into the logits thousands of tokens later.

   The distinctive problem is deciding whether to spend bytes preventing an upstream recurrent error or preserving the downstream record of that error. KV alone lacks the independently quantized recurrent source. State alone lacks the persistent, individually retrievable record. Generic interactions between quantizers are not novel.

3. **Measure the interaction before building an allocator.** On identical teacher-forced tokens, let \(D(A)\) be summed KL from the reference under cut schedule \(A\). For a state cut \(s\) and a KV cut \(k\), measure

   \[
   I_{sk}=D(s,k)-D(s)-D(k)+D(\varnothing).
   \]

   Identify the proposed cause by replacing the downstream KV writes during the state perturbation with reference writes, applying the same KV codec, and measuring how much late interaction disappears. Inspect retrieved-token attention and logit displacement. A nonzero factorial interaction alone does not establish the cause.

   If supported, calibrate signed interactions offline by state head, downstream KV head, width transition and write cohort. For candidate cut \(a\), use

   \[
   P(a\mid A)=
   \frac{\widehat{\Delta D}_a+
   \sum_{b\in A:\,\mathrm{opposite\ memory}}
   \widehat I_{ab}}{\mathrm{bytes\ freed}(a)}.
   \]

   Here \(A\) records prior transitions with their actual timing, including which KV cohorts were written under each state width. Choose the smallest legal price and update both sides. This is a pairwise approximation requiring held-out selection tests.

   Closest from the supplied descriptions are LoopKV for replay measurement and 2611.38968 for joint budgeting. Neither description includes pricing the downstream record of recurrent error conditional on its subsequent quantization. Priority remains unverified.

4. **Target 8K at .50.** The supplied practical ceiling over X is about 10 points there, approximately zero at .60 and above. I forecast 0–2 points. The large 4K .50 margin over fixed-state PM-KVQ is particularly misleading as evidence of remaining opportunity. At the all-2-bit floor every legal ordering has identical capacity. Only the trajectory can improve.

5. **First test, no block implementation.** Use the 40 paired texts and one prespecified, realistic bundle of X’s state transitions crossed with downstream KV transitions. Pulse the state cuts for 128 tokens, restore reference recurrent state, retain the written KV, and measure subsequent KL in four factorial arms. Reuse reference traces and time one quartet before sizing the run to two GPU-hours. Compute

   \[
   R=\frac{\sum_x|I_x|}{\sum_x[D_x(s,k)-D_x(\varnothing)]}.
   \]

   Kill this direction if \(R<0.05\). Forecast **0.03**. If it passes, run the write-replacement control before fitting anything. Even a large interaction must change the ordering of affordable cuts to be useful.