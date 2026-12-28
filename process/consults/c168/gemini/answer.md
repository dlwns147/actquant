### 1. Root Cause in State Equations
For a recurrent head $h$, the state evolves as $S_{h,t} = A_{h,t} S_{h,t-1} + B_{h,t}$ (for DeltaNet, $A_{h,t}=\alpha_{h,t}(I-\beta_{h,t}k_{h,t}k_{h,t}^\top)$, $B_{h,t}=\beta_{h,t}v_{h,t}k_{h,t}^\top$). Quantizing each write to width $b$ injects noise $\epsilon_{h,t}^{(b)} = Q_b(\cdot)-(\cdot)$, so state error accumulates as:
$$\Delta S_{h,t} = \tilde{S}_{h,t} - S_{h,t} = \sum_{\tau=1}^{t}\!\left(\prod_{u=\tau+1}^{t} A_{h,u}\right)\epsilon_{h,\tau}^{(b)}$$
(plus delta-rule feedback $-\beta_{h,t}\Delta S_{h,t-1}k_{h,t}k_{h,t}^\top$ into later writes).

- **Which read fails, at which tokens:** The associative readout $\Delta o_{h,t} = \Delta S_{h,t} q_{h,t}$ fails at **sparse, sharp recall tokens** querying old bindings: (i) clue/house digits and attribute values (deduction bindings in X-dear slow heads V, C, D-V $\to$ **solving loss**, entropy rising $.209\to.334$, $.370\to.571$), and (ii) literal schema keys (`' Name'`, `'house 2'`) in slow heads including W ($\to$ **exact-wording loss**, 21/29 ended wrong puzzles in W).
- **Why it builds up:** One step's $\epsilon_{h,t}^{(b)}$ is tiny (first ~95 tokens $\Delta H=+.001\text{ to }+.004$; 3-bit C median loss 0.14%). Error integrates over $\sim\tau_{\text{half}}$ steps in $\Delta S_{h,t}$, then compounds autoregressively once one blurred/flipped binding enters the context.
- **Why X's mean price misses it:** X averages a first-order, single-token approximation $\frac{1}{2}(\Delta\log p_t(x_t))^2$ uniformly over all $T$ tokens. Filler tokens (>90%) need no exact recall, diluting rare catastrophic retrieval spikes and missing multi-step state buildup—hence X prices W@2 (`.012`) near V@3 (`.0146`) and C@3 (`.0159`).

### 2. The Score
On $N$ label-free, long self-generated rollouts of the unquantized model on general non-benchmark prompts ($T \ge 2048 \gg \tau_{\text{half}}$ so $\Delta S_{h,t}$ reaches steady state), run multi-step quantized replay for single head $h$ at width $b$ to obtain baseline $p_t$ and perturbed $\tilde{p}_t^{(h,b)}$. Define the threshold-free **entropic-risk KL** (log-mean perplexity inflation at unit nat scale):
$$C(h,b) = \log\!\left(\frac{1}{T}\sum_{t=1}^{T}\exp\!\Big(D_{\text{KL}}\big(p_t \,\|\, \tilde{p}_t^{(h,b)}\big)\Big)\right).$$
When noise is diffuse ($d_t \ll 1$), $C\approx\text{mean}(d_t)$; when sparse recall tokens spike ($d_t\gtrsim 1$ nat), $e^{d_t}$ exponentially upweights chain-breaking failures with zero hand-set thresholds.

- **KV heads:** Quantize single KV head $h_{\text{KV}}$ to width $b$ on the same replays and apply the identical $C(h_{\text{KV}},b)$ formula.
- **Queue:** When memory is full, pop the head-width drop minimizing marginal harm per byte freed: $\frac{C(h,b') - C(h,b)}{\Delta M(h, b\to b')}$ ($C(h, b_{\text{base}})=0$), unifying recurrent and KV heads.

### 3. Cheapest Decisive Test ($\le 2$ GPU-hours)
Replay baseline + the 7 cuts (`A@2, W@2, D@3` vs `V@3, C@3, D@2, C@2`) teacher-forced on 32 unquantized 2,048-token calibration rollouts ($\approx 0.5\text{M}$ tokens, $<1$ GPU-hour), saving per-token logits.
- **Separation target:** $\{A@2, W@2, D@3\} < \{V@3, C@3, D@2, C@2\}$ with zero overlap under $C(\text{arm})$.
- **Kill number:** Spearman $\rho < 0.85$ against the 7-arm puzzle-grid-loss order, OR $\frac{\min(C(V@3),\,C(C@3),\,C(D@2))}{\max(C(W@2),\,C(D@3))} < 1.5$.
- **Forecast:** Pass with $2\text{--}3\times$ separation between V@3/C@3 and W@2/D@3. Main risk: sharp exact-key spikes lifting W@2 under pure KL—immediately checkable on the same stored logits via $\Delta H_t^+ = \max(0, H(\tilde{p}_t)-H(p_t))$.

### 4. The Maths Side (Endless Re-checking)
**Do nothing in the score.** Endless re-checking is a baseline decoding quirk (exact 16-bit loses 29 pts to a 7 MB plan), and W@2 hurts exact wording (21/29). Accurate harm ranking protects V/C and naturally queues A, B, D@3, W first under tight memory—yielding any closing gain incidentally without added forgetting.

### 5. Nearest Papers & Novelty
1. **STEPQuant** ([arXiv:2609.38169](https://arxiv.org/abs/2609.38169)): delta-rule state quantization via error magnitude and lifetime; no tail-KL logit score or unified KV queue.
2. **PM-KVQ** ([arXiv:2505.18342](https://arxiv.org/abs/2505.18342)): progressive mixed-precision KV quantization for long-CoT; KV-only.
3. **KVQuant** ([arXiv:2401.18079](https://arxiv.org/abs/2401.18079)): sensitivity-weighted KV quantization; mean Fisher sensitivity, KV-only.

**Is it ours?** Yes—threshold-free entropic-risk KL from multi-step single-head replay unifying recurrent-state and KV heads in one harm-per-byte queue.
