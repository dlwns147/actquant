```
## Problem

Does recurrent-state quantization systematically weaken useful head outputs even when rounding errors average to zero? Can that effect predict which heads deserve more bits at 4.45 bits per state value?

Qwen3.5 normalizes each head’s readout before gating and output projection (Hugging Face modeling_qwen3_5.py, lines 662–667). Noise perpendicular to a clean readout rotates it. Opposite rotations cancel sideways but both reduce its component along the original direction.

## Who would decide differently, and how

Developers allocating recurrent-state precision would protect heads whose useful signals are systematically weakened, even when their absolute state errors are small.

E-0190/results/s2.json gives the opportunity. RSR beats HX by 5.84 accuracy points [3.47, 8.20], with 1,353 fewer generated tokens and 5.99 points fewer capped answers. RSR still trails exact state by 2.84 points. Explaining both comparisons would guide the next allocation.

## Why it is open (closest work and what it leaves)

GGA+PW (arXiv 2610.39931) prices residuals using gradients. STEPQuant (2609.38169) considers lifetime and spatial sensitivity. PACE (2610.29545) changes rounding frequency and channel grouping. Scale feedback (2610.15139) explains growing state errors. None establishes whether systematic attenuation after normalization drives the ordering of competitive allocations. Gradients capture local rotations but miss their second-order directional bias.

## First measurement (a first sign within 2 GPU-h, or the charter's smaller cap; then what a deciding test needs) and what each outcome means

For clean readout x and perpendicular error e, averaging unit-normalized x+e and x−e gives normalized x multiplied by 1/sqrt(1+||e||²/||x||²). Prove the corresponding expression with RMSNorm’s epsilon. First counterexample to seek is predominantly parallel error.

Replay HX, RSR and DBR on identical benchmark-free reasoning prefixes. Measure actual signed attenuation per head. Restore only the missing clean-direction component after normalization, retaining sideways error. Compare against equal-energy sideways correction. Record logits, entropy and thinking-exit probabilities.

Selective recovery supports attenuation. Equal recovery favors general distortion. Then derive and freeze a per-head width forecast from clean traces, compare against GGA, accumulated-error costs and RSR at equal measured bytes, and judge fresh 16K MATH and ZebraLogic generations.

## What ends it

Stop if attenuation fails to explain the existing ordering, or its forecast cannot improve decisions beyond the strongest control.

## Best candidate from the other way in

Serving operators choose between cheap recurrent-state storage and consistent prefill/decode behavior. vLLM issue #68338 reports longer Falcon-H1 outputs and a float32 workaround costing twice the state memory and 5% throughput. Does chunked calibration select the wrong mixed precision for tokenwise decoding? Replay identical prefixes both ways and measure allocation reversals and their free-generation cost. This ranks second because the deployment evidence comes from another architecture.
```