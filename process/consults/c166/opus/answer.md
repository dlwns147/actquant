1. **Root cause.** Cutting a head does two separate things. It leaves a fraction ρ_b of old content behind on every write (forgetting). It also adds fresh rounding noise δ_b², which builds up over the half life τ_h. What that does to the answer is a signed second-order term:

  Δ_h(b) ≈ −ρ_b·R_h + ½·tr(H_h Σ_h(b)), with Σ_h(b) = δ_b²/(1−λ_h²) ≈ δ_b²·τ_h/(2 ln 2)

  Here H_h is the curvature, with respect to head h's state, of the log-probability of correct, finished solutions, and R_h is what that content is worth. C loses almost nothing at 3 bit (0.07 %), but its noise builds up over 15–79 tokens. Its harm is noise, not lost content, so the 2-bit and 3-bit cuts hurt about equally (−45.5 vs −39). W and V are equally slow, so Σ is of the same order for both. What differs is H: X's price is 30× higher for V (0.366 vs 0.012), so V's content is read precisely and H is negative. For W, the 2-bit forgetting (4.45 % per write caps the half life near 15 tokens) breaks a self-reinforcing "keep checking" loop.
  **What would refute it:**
  - C at 3 bit still hurts when only the *read* copy is quantized and the state is written exactly (no build-up). Then the harm is read precision, not build-up.
  - The measured signed value has the same sign for W and V.

2. **Method.**
  - **Value.** v_h(b) = mean over tokens of [log p(y | head h at b) − log p(y | 8 bit)], teacher-forced on the model's own correct, finished calibration traces (KV at 4 bit, other heads at 8). The head is run in fp32 to stay under the bf16 noise floor. The exact rounding error is known, so one forward-mode pass per head gives both the first- and second-order terms.
  - **When.** Heads with v_h(b) > 0 are cut at the fork, all at once. The zero is the natural zero, not a set threshold, and this frees 1.87 MB. Heads with v ≤ 0 join one queue with KV blocks, which carry the same value measured on the same traces. When memory is full, the item with the smallest loss per byte goes first.
  - **Constants.** Widths {8, 3, 2} come from the codec, bytes from the memory layout, traces from the calibration items. The 100/100 maths/puzzle mix is a weighting I chose; I admit that.

3. **Is W's gain just forgetting?** Probably yes, and a reviewer would say so: "you made 162 slow heads fast. W at 3 bit (0.07 % loss) gives nothing (26.5); only 2 bit (4.45 %) works. Puzzles that end are 78 % right, not 100 %. It ends sooner, and wrongly." The test that answers it is three arms on W, all at 8 bit:
  - a matched-decay arm: exactly 4.45 % of old content lost per write, no noise;
  - a matched-noise arm: the same Σ, with retention corrected;
  - the 2-bit arm itself.

  Report the share that ends and the share right among those that end. If matched decay gives ≥ 80 % of the +52, call the gain forgetting by measured value, which the rules allow when it comes from a measured value. It is then not a new mechanism.

4. **Nearest work.**
  - [STEPQuant](https://arxiv.org/pdf/2609.38169) and DAMP (cited in [Joint KV/state](https://arxiv.org/pdf/2611.38968)) set bits by lifetime or decay. They have no sign, and lifetime cannot tell W from V.
  - [Low-Bit GDN: GGA+PW](https://arxiv.org/pdf/2610.39931) uses squared gradient sensitivity, X-like and unsigned.
  - [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/pdf/2606.00206) and [Hold Onto That Thought](https://arxiv.org/abs/2512.12008) find that compression makes texts *longer*. We see the opposite, per head.

  The claim is thin if part 3's control shows it is forgetting. What would then be new is only the signed, per-head value.

5. **Next run.** First a free gate on calibration only: v must give the right signs for all 9 table rows (W+, V−, C3−, D2 maths+/puzzles−). If it fails, stop.
  - **Setting:** method X at 0.50, length 8K, where X is weakest (maths 39.6).
  - **Arms:**
    - **X**
    - **S:** X plus the signed value
    - **S-decay:** heads with v > 0 held at 8 bit with matched decay, to test forgetting
    - **S-random:** heads cut early chosen at random, same bytes, same half-life quarters, to test selection
  - **Cost:** about 1.4 GPU-hours each, same items and seeds as the main table, 5.6 GPU-hours in total.
  - **Kill:** S − X below +3 points on the mean, or puzzles down more than 5.
  - **Forecast:** maths +14 (to about 54), puzzles −4 (to about 70).
  - **Weakest point:** teacher forcing scores traces the uncut model already finishes, and only 22 % of maths traces finish. The benefit happens while the model generates freely, so the value may miss it. It also assumes single-head values add up across 162 heads, and A+B already does not add up (−1.5 vs −0.5 + 1.0).

I answered from `facts.md` in this folder only. I did not open `../c165/facts.md`, because you said to read only this folder. I gave the answer here rather than in a file.

Sources:
- [STEPQuant](https://arxiv.org/pdf/2609.38169)
- [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968)
- [Low-Bit GDN GGA+PW](https://arxiv.org/pdf/2610.39931)
- [LeapQuant](https://arxiv.org/pdf/2609.38166)
- [LinQuant](https://arxiv.org/pdf/2610.39418)
- [Quantizing Recurrent LMs Is Easier Than You Think](https://arxiv.org/pdf/2611.01864)
- [Quantized Reasoning Models Think They Need to Think Longer](https://arxiv.org/pdf/2606.00206)
- [Extreme Low-Bit Inference in Reasoning Models](https://arxiv.org/pdf/2606.02011)
- [Quantization Hurts Reasoning?](https://arxiv.org/html/2504.04823v1)
- [Quantization Inflates Reasoning](https://arxiv.org/pdf/2606.25519)
- [Hold Onto That Thought](https://arxiv.org/abs/2512.12008)
- [OVAL](https://arxiv.org/pdf/2610.06686)
- [OjaKV](https://arxiv.org/pdf/2509.21623)
- [InfoKV](https://arxiv.org/pdf/2606.26875)
