**1. Root Cause**
Quantizing recurrent head $h$ to $b$ bits creates a trajectory error $\delta_{h,t}^{(b)} = S_{h,t}^{(b)} - S_{h,t}^{(8)}$ combining coherent old-state shrinkage ($-\rho_{h,b}S_{h,t}$) and rounding noise ($\varepsilon_{h,t}^{(b)}$) accumulated over effective half-life $\tau_{h,b}$, yielding signed calibration NLL change:
$$\Delta\mathcal{L}(h,b) = \underbrace{\mathbb{E}_t[g_{h,t}\!\cdot\!\delta_{h,t}^{(b)}]}_{\text{signed drift (can be }<0\text{)}} + \underbrace{\tfrac{1}{2}\mathbb{E}_t[(g_{h,t}\!\cdot\!\delta_{h,t}^{(b)})^2]}_{\text{unsigned accumulated noise }\ge 0},\quad g_{h,t}=\nabla_{S_{h,t}}\mathcal{L}_t.$$
Equally slow **W** and **V** ($\tau_h\ge 32$) diverge because **W** has tiny readout curvature (2-bit Price X $=.012$) so 2-bit shrinkage ($\rho_2=4.45\%$/write, capping $\tau_{h,2}\approx 15$) produces beneficial negative drift exceeding its noise, whereas **V** has $30\times$ higher curvature ($0.366$) so both terms corrupt active state. **C** hurts puzzles at 3-bit ($-39.0$) despite negligible shrinkage ($\rho_3=0.07\%$) because 3-bit leaves $\tau_h$ uncapped, letting rounding noise accumulate over $\tau_h\in[15,79]$ steps in high-$g_h$ heads (per-token Price X misses this $\propto\tau_h$ amplification). *Refutation:* (a) unbiased stochastic 3-bit rounding on C/V (zero shrinkage, matched variance) recovers puzzles, or (b) noiseless 4.45%/write decay on 8-bit W fails to reproduce W's math gain.

**2. Method (Signed-Trajectory Queue, STQ)**
On calibration data only, run one backward pass for $g_{h,t}$ and single-head $b$-bit vs 8-bit law replay for $\delta_{h,t}^{(b)}$. Define the value of cutting head $h$ to $b$ bits (nats/token) as $V(h,b)=-\Delta\mathcal{L}(h,b)$ above. Every constant comes from second-order Taylor/Gauss-Newton expansion (`1` on first order, `1/2` on Fisher curvature; zero hand-set thresholds).
- *When cut:* Any head with $V(h,b)>0$ ($\Delta\mathcal{L}(h,b)<0$) strictly improves calibration NLL while freeing memory, so it is cut to $\arg\max_b V(h,b)$ **at once** ($t=0$, freeing ~1.87 MB for W immediately).
- *Shared KV queue:* Remaining head moves ($V\le 0$) and KV-block drops wait until **memory is full**, sharing one min-heap ordered by nats/token per byte freed: $c(u,b'\!\to\!b)=[\Delta\mathcal{L}(u,b)-\Delta\mathcal{L}(u,b')]/[M(u,b')-M(u,b)]$, with KV scored by the same second-order $\Delta\mathcal{L}$ on $(K,V)$ error. Because replayed $\delta_{h,t}^{(3)}$ integrates $\tau_h$-step noise, V's $c$ exceeds KV's, holding V at 8-bit (~1.79 MB, paid by early W).

**3. Is W Just "Forgetting" or "Ending Sooner"?**
A sceptical reviewer will say yes: W drops accuracy of ended calibration puzzles from 100% to 78%, and math misses are unfinished, so 2-bit shrinkage merely breaks CoT loops to beat the token cap. *Decisive measurements:* (a) teacher-forced NLL on ground-truth late steps ($t>2048$, no `EOS`), (b) accuracy within matched generation-length bins or an uncapped budget, and (c) 8-bit W with matched 4.45%/write scalar decay—if it matches 2-bit W, claim it honestly as quantization-induced stale-state damping.

**4. Nearest Papers & Claim Strength**
1. [PM-KVQ (arXiv:2505.18610)](https://arxiv.org/abs/2505.18610): progressive mixed-precision KV quantization for long-CoT; cannot budget recurrent states jointly with KV (scores 28–35 at .50) or exploit signed state drift.
2. [Quamba (arXiv:2410.13229)](https://arxiv.org/abs/2410.13229) & [MambaQuant (arXiv:2501.13484)](https://arxiv.org/abs/2501.13484): static/rotated PTQ for SSM weights/activations; cannot schedule live head-level sub-4-bit KV+state compression and treat all error as unsigned harm.
*Is the claim thin?* Yes if framed as "+52 math from quantization"; **no** if framed as unifying KV and single recurrent heads via signed multi-step trajectory NLL/byte, fixing both V's 3-bit puzzle collapse and W's late cut with zero tuned thresholds.

**5. Next Run (.50, 8K, ≤ 6 GPU-hours)**
Run **8K at .50** (X's worst .50 point: 39.6 maths / 73.9 puzzles / 58.2 mean; ~2× cheaper than 16K).
- *Arms:* (1) **STQ**; (2) **X** baseline; (3) **UTQ** (STQ minus the signed first-order term: protects V, no early W); (4) **UTQ + 4.45%/write 8-bit decay on STQ's $t=0$ heads** (tests Q3).
- *Kill number:* Kill STQ if maths $<50$ ($<+10$ vs X), puzzles $<71$ ($>3$ pt drop vs X), or STQ$-$UTQ maths $<+8$.
- *Forecast:* Maths **+18 to +26** (58–66), puzzles **+2 to +6** (76–80).
- *Weakest point:* Teacher-forced calibration NLL may not give $\Delta\mathcal{L}(h,2)<0$ for W if stale-state drift only emerges in free-generation rollouts, collapsing STQ into UTQ.
