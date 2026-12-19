# E-0164 frozen reference: STEP + PureWrite-S8 (and the same reference applied to GGA+PW and the Eq. 8 DP at 5.79 bits)

Frozen before any comparison of this experiment. Code: `code/ref163.py` (copied unchanged to gs15 `/SSD/actquant_rloop/E-0164/code/ref163.py`), sha256 `5accc9e80e45736d499e79fced0c3b957ad24e4163ddf92d8e167b016d8ce785` = the E-0163 frozen file, byte for byte. The sha256 of this text is in `results/reference.sha256`.
Upstream: StateQuant `71d6db63fa5d330dc21c296764c133f47ca20929`; `step_quant.py` 78d6ceb3…, `kernels/_stepquant_triton.py` cc1d1870…, `methods_ext/gga.py` 9b45403d… (hashes as in experiments/E-0163/results/reference.md).

## Why one reference code serves STEP, GGA and the DP (read from the repository, not assumed)

* `gga.py` header: GGA's candidate quantizers are "STEPQuant's candidate quantizers (`step_quant.fit`)"; the row impact `w` "is STEP's". `GGA.quantize` is `StepQuant.quantize`, which calls the Triton `_fit_parts` of `_stepquant_triton.py`.
* `PureWrite(base)` takes `base: StepQuant` and uses only `base.quantize(·, layer)` and `base.plan` (widths, `w`). STEP+PW is `PureWrite(StepQuant)` with the STEP plan; GGA+PW is `PureWrite(GGA)`. Nothing in the step differs.
* The three differ only in the plan file: widths per head and the 16-bit (fp16 pivot) set (STEP579: widths 2/4/6/8/16 = 382/118/154/82/32 heads; GGA579: 353/157/158/68/32; DP579 (Eq. 8 DP): 242/107(3-bit)/134/163/112/10).
* So the E-0163 reference (state and queue apart, the repository Triton fit, PW-S8 cadence, prompt end at full precision then one fit, fp16 pivots without queue) is the STEP+PW reference with the STEP plan as input. The text of `experiments/E-0163/results/reference.md` (steps 1-8 and the list of packed-engine differences) applies without change, with one entry added: **the packed pass 2 reads the stored fp32 tile (`RC=0`) in every run of this experiment**; the recompute path (`RC=1`) is not used, because E-0163 p1 found it to be the source of the one unexplained element.
* Plans (sha256, equal to `planpt156.json` of E-0156): STEP579 `1f8028f7…f8206`, GGA579 `e6102c78…`, DP579 `54766c43…`; see `results/frozen_inputs.sha256` (full hashes).

## Same-input check (unchanged from E-0163 `st163.py`)
Inputs: `E-0159 cap/cap_a.pt` = real decode inputs of 4 items captured from plain vLLM with an fp32 state and no state quantisation (`cap159.py`), so the capture does not depend on any plan; all three plans use the same q, k, v, a, b and prompt-end state. 24 layers, 2,048 steps, resync from identical state + queue at 51 checkpoints (t = 0..11, 15-17, 24, 32, 40, 48, 56, then every 64), classification by `st163.classify` (float64 locator, bounds 12 u / 20 u / 8 u as in the E-0163 reference). A mismatch is "unexplained" only if it is outside that bound.
