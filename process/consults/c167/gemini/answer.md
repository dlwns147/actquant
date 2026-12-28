**1. Label-free "gain" for W is impossible.**
Let $p_0(y|x)$ be the exact model and $p_\theta(y|x)$ a quantized plan.
- *Self-referenced metrics* (KL, state error $\|S_\theta - S_0\|^2$, Fisher/Price X $\frac{1}{2}\mathbb{E}_{p_0}[(\Delta\log p)^2]$) satisfy $D(p_0, p_\theta) \ge D(p_0, p_0) = 0$. Because $p_0$ is the global optimum yet lacks W's $+52$ maths gain, no $p_0$-referenced score can call W a strict gain.
- *Model-sampled text* ($y \sim p_0$): cross-entropy is $H(p_0, p_\theta) = H(p_0) + D_{\mathrm{KL}}(p_0 \| p_\theta) \ge H(p_0)$, and the first-order term vanishes identically:
  $$\mathbb{E}_{y\sim p_0}\!\left[\nabla_\theta \log p_\theta(y)\big|_{\theta_0}\right] = \nabla_\theta \sum_y p_\theta(y) = 0.$$
- *External unlabelled text* ($y \sim q \neq p_0$): $\Delta H_q = D_{\mathrm{KL}}(q \| p_\theta) - D_{\mathrm{KL}}(q \| p_0)$ can theoretically be negative, but on 32 calibration texts it has no sign (W@2-bit: $-0.0002\,[-0.0007, 0.0003]$ nats/token). Teacher-forced NLL cannot see free-running rollout stalling (ended texts are 97–100% right; misses are unfinished), and scoring non-termination alone is forbidden.
- *Safety vs. harm*: Price X separates W@2-bit ($0.012$) from V@2-bit ($0.366$) and C@2-bit ($0.188$), **but fails at 3-bit**, where V ($0.0146$) and C ($0.0159$) nearly tie W@2-bit ($0.012$) despite $-41.5$ and $-39.0$ puzzle drops.

**2. N/A** (impossible per 1).

**3. Strongest honest contribution left: proactive joint allocation (timing + tail-sensitive score).**
Drop any claim of a label-free gain detector. The honest contribution is **horizon-aware, threshold-free joint state+KV allocation** over single heads:
- *Timing*: Replace X's reactive `memory full` trigger (which delays cutting W until $0.92\text{–}1.0$ of the length wall and forces emergency cuts to V) with a continuous Lagrangian allocator $\min_\theta \sum_h c_h(b_h) + \lambda \sum_h m_h(b_h)$ applied from $t=0$ for the target budget. Cutting cheap heads (A, B, W) up front frees $1.87\text{ MB}$—almost exactly the $1.79\text{ MB}$ required to hold V at 8-bit instead of 3-bit.
- *Score*: Replace token-averaged first-order Price X with a **long-lag or upper-quantile KL sensitivity** under quantized state replay on unlabelled calibration texts, so rare high-impact retrieval tokens in V and C at 3-bit are not diluted by token averaging.
- *Required bar*: Break the `.60 4K` tie ($>75.2$ vs. both X and PM-KVQ+GGA+PW mean-5) and beat X at `.60 8K` ($>66.5$, vs. PM-KVQ+GGA+PW $62.0$); at `.50`, maintain/beat X at `4K` ($\ge 64.2$) and exceed `8K` ($>58.2$, lifting maths above $39.6$ without losing puzzles $\ge 73.9$, well above PM-KVQ+GGA+PW's $47.8$/$45.5$).

**4. Nearest papers:**
1. *Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs* (2026) — [arXiv:2611.38968](https://arxiv.org/abs/2611.38968)
2. *PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs* (2025) — [arXiv:2505.18610](https://arxiv.org/abs/2505.18610)
3. *LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization* (2026) — [arXiv:2609.38166](https://arxiv.org/abs/2609.38166)
