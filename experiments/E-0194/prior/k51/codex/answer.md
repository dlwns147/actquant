```text
VERDICT: GO — Whether accounting for reinforcing write errors changes which heads deserve the last available bits after matching realized forgetting remains open. Size unknown.

Proposed decision
1. Calibrate write constants to hold each head’s measured forgetting at a fixed target.
2. For each candidate width, estimate individual write effects e_t and score max(Σ‖e_t‖², ‖Σe_t‖²).
3. Allocate widths by marginal damage reduction under the resident-byte budget.

Closest published work

[Global Gradient-aware Allocation](https://arxiv.org/html/2610.39931), October 2026, §4.2.2, Eq. 8 and Appendix B.2. “The sum of these head costs then forms the global allocation objective.” Already solves the discrete head-width problem using diagonal gradient-weighted residuals. Omits interactions across writes and matched forgetting.

[Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/html/2611.01864), November 2026, §4.3, Proposition 3, Fig. 3d. “Under SR, these interactions vanish in expectation.” Explicitly derives both error energies for scalar decay and observes reinforcement under nearest rounding. Uses this to choose rounding. No maximum-based allocation.

[Cannot Forget, Cannot Stop](https://arxiv.org/html/2612.29580), December 2026, Fig. 3b, Table 1, Appendix E. “Its ratio to exact decay tracks write magnitude as predicted.” Measures realized forgetting and intervenes on memory duration. Protecting the slowest 10% of Qwen3.5-9B heads in FP32 removes 88% of excess budget hits. Does not match forgetting across candidate widths.

[STEPQuant](https://arxiv.org/html/2609.38169), September 2026, §3.2, Eq. 7. “Lifetime-aware Bit Allocation assigns higher precision to units with larger quantization errors and longer memory lifetimes.” Weights reconstruction damage by estimated gate retention.

[Low-Bit Recurrent States](https://arxiv.org/html/2609.30950), September 2026, Proposition 1. “Cross terms vanish.” Derives readout-weighted allocation assuming uncorrelated writebacks.

Need and decisive comparison

Hybrid-model serving teams face a real allocation decision. GGA Table 7 reports Qwen3.5-4B seven-task accuracy of 69.83% versus STEP’s 63.67% with identical PW-S8 windows at 5.784 versus 5.790 bits/value. That 6.16-point difference establishes allocation sensitivity, not remaining recoverable loss.

Compare against GGA+PW-S8 at equal packed peak bytes. First verify that the forgetting target is attainable without destroying useful memory. Then measure held-out accuracy and termination under paired bit exchanges, crossing matched versus native forgetting with diagonal versus maximum scoring. Include stochastic rounding. The maximum itself needs justification because cancellation can be genuine.

File IDs — full text opened
arXiv:2610.39931 | part | global discrete allocation
arXiv:2611.01864 | part | both error energies
arXiv:2612.29580 | part | realized forgetting and selective precision
arXiv:2609.38169 | part | lifetime-weighted head widths
arXiv:2609.30950 | part | independent-error allocation
arXiv:2608.27513 | part | decay-weighted channel protection, fixed quota per head

File IDs — listing only
arXiv:2610.15709 | part | preserves writes through directional rounding
arXiv:2610.15139 | part | isolates scale feedback and accumulated damage
NeurIPS2026-LCFM-173810 | part | same scale-feedback study
NeurIPS2026:173810 | part | same scale-feedback study
arXiv:2611.38968 | part | feedback corrects accumulated state errors
arXiv:2611.12127 | part | rounding intervention changes termination
arXiv:2609.39185 | part | controls temporal rounding correlation
arXiv:2610.29545 | part | changes writeback frequency
arXiv:2609.04490 | part | measures lost recurrent writes
arXiv:2611.40077 | part | intervenes on forgetting
arXiv:2612.12939 | part | lifetime-corrected pruning sensitivity
arXiv:2611.07552 | part | budgeted head ranks
arXiv:2612.28739 | part | decay-informed rank selection
arXiv:2610.36617 | part | spectral rank allocation
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2610.39418 | different | equivalent recurrence reparameterization
arXiv:2609.04098 | different | weight and activation quantization
arXiv:2612.02307 | different | shared state basis
arXiv:2609.33051 | different | compressed reads retain full writes
arXiv:2605.22791 | different | independently learned erase/write gates
arXiv:2605.22791v2 | different | same gate architecture
arXiv:2612.21564 | part | coupled residual precision allocation
OpenReview:Ha1JYBbjAn | part | head precision and scale interactions
arXiv:2610.18642 | part | additive gradient-based cache allocation
arXiv:2605.06675 | part | separable rate-distortion allocation
arXiv:2605.08317 | part | joint eviction and precision allocation
arXiv:2605.18475 | part | global constrained bit allocation
arXiv:2611.35589 | part | Fisher-based compression allocation

Access failures: none among the six full texts opened.
```