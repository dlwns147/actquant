# E-0048 smoke (exec_1, 2026-12-08)

Code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0048): dc78a2eb120b2cd387b61a768492f000919dfdd69b8300361836f57d6ec4e4c3  -
(the search_tf5 files are NEW files: quant/kivi_utils/csrc/packed_attn.cu, quant/kivi_utils/packed_attn.py, model/tf5/kivi_packed.py)

## Sanity test (code/test_kernels.py, run E-0048-unit-gs15-r5b, RTX PRO 6000 sm_120; results/smoke/unit_gs15/unit_tests.json)
- expected: packed kernels == fp32 reference on fake_quant arithmetic; actual max err <= 2.2e-5 on |logits| <= 61; tolerance 1e-5 x max(1,|ref|) + 1e-4 -> 96 / 96 pass
- expected: packer codes == fake_quant (bf16 arithmetic); actual max abs diff 0.0; tolerance 0 -> 8 / 8 pass
- expected: PackedKIVICache contents == KIVIFakeCache contents over prefill + 200 steps; actual max abs diff 0.0; tolerance 0 -> 16 / 16 configs pass
- expected: packed decode == fp32 attention on the same cache; actual rel. output error <= 0.39%; tolerance 0.5% (bf16 output rounding) -> 16 / 16 pass
- total 140 / 140 (unit_gs15-r5b log). sm_89 (L40S) copy: E-0048-unit-L40S queued (partition drained).

## Production scorer on 1-2 units (run E-0048-smoke-qwen25-r5; parity.py -> aggregate.py -> score.py)
model|config|arm                     n   agree   |dlp|  ident  maxdl err  nf acc  mism(margin) tok/s(arm/fake) | vs fake32: agree |dlp| ident
qwen25|b2_g128_s8_t1|fake32          2 0.9922 0.0154 0.500 2.41   0   0 n    {'<=0.125': 1} 46.6/44.8 | - - -
qwen25|b2_g128_s8_t1|new             2 0.9766 0.0235 0.000 1.58   0   0 n    {'<=0.125': 2, '>0.5': 1} 32.8/44.8 | 0.9688 0.0234 0.000
qwen25|b2_g32_s0_t0|fake32           2 0.9844 0.0118 0.000 0.81   0   0 n    {'<=0.125': 2} 46.7/42.9 | - - -
qwen25|b2_g32_s0_t0|new              2 0.9688 0.0123 0.000 1.11   0   0 n    {'<=0.125': 4} 40.3/42.9 | 0.9844 0.0140 0.500
qwen25|b2_g32_s0_t0|old              2 0.9688 0.0394 0.000 8.53   0   0 n    {'<=0.125': 4} 33.7/42.9 | 0.9844 0.0399 0.000

score.py output (python scripts/score.py experiments/E-0048 --results results/smoke):
{
 "verdict": "none",
 "problems": [
  "no ```predictions block with rows in prereg.md"
 ],
 "units_short": {},
 "units_required": 0,
 "checks": [],
 "prereg_sha256": "384c47326e13c5f9f6959475bc14cb76a5ca9f9192948eb6943fa46011238282",
 "lock_ok": true,
 "source": "results/smoke/per_unit.jsonl"
}

Reading: per_unit.jsonl and metrics.json are written; score.py has no win / kill rows to evaluate (prereg without a
predictions block) -> verdict "none" with that problem. Acceptance is computed by code/aggregate.py (prereg thresholds).

## Re-score on the code of the full run (after aggregate.py learned to read sub-folders; finalize.sh added)
Code hash: 99c5016f9d1954e93b93029eae2ca4d4a6d8492f483004b9877539a0cf5753ac  - (parity.py / common.py / search_tf5 unchanged since run E-0048-smoke-qwen25-r5)
aggregate.py output identical to the table above; score.py: "verdict": "none", no ```predictions block with rows in prereg.md

## L40S (sm_89) sanity test (exec_2, 2026-12-08; run E-0048-unit-L40S-gs14-r2, gs14 GPU 4, venv torch 2.11.0+cu126 / transformers 5.26.0)
Expected: every test within its tolerance (kernels 1e-5 x max|logit| of the fp32 reference; packer == fake_quant exactly;
PackedKIVICache == KIVIFakeCache contents exactly; decode vs fp32 attention <= 0.5% relative output error).
Actual: 140 / 140 pass (results/smoke/unit_L40S/unit_tests.json; 48 qk + 48 pv + 16 cache + 16 decode + 8 packer + 4 info),
0 failed; largest decode rel_out_err 0.0034 (b4 g128 sink8 think1). First attempt (-gs14) failed before any test
(container without USER: getpass KeyError), fixed in code/gs14.sh.
Code hash at end of exec_2 (find code -type f | sort | xargs sha256sum | sha256sum): bcc7bb39ba587b845d19acf30e7b8bf97ce1d9875e22c34283d1bee3f3157b0c  -
(code added this call: gs14.sh, prefill_check.py, breakdown.py, floor.py; parity.py / common.py / aggregate.py / test_kernels.py /
bench.py unchanged since the full run)
