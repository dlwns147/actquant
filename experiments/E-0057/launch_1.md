```launch
ok_to_launch: false
code_sha256: 5fb91463554e395ca6a3cb72d238a2f1f38e0f8edb74c5bd02fe66be67cf3d46
issues:
- {where: "code/run57.py:prefill loop", registered: "The paired 32K contrast s3_ing minus s3_dec isolates ingestion writeback.", computed: "s3_ing prefills at batch size 3, while s3_dec and fp prefill at batch size 1. The FP sanity check measured logit differences of 0.22–0.28 between batch sizes.", flip: "Batch size can change a greedy answer and its wrong-record indicator, affecting both the primary net count and the ingestion increment.", fix: "Use the same prefill batch size for all arms. Running each ingestion arm at batch size 1 matches both controls."}
- {where: "results/smoke/smoke.md:Smoke through the production scorer", registered: "Each point row requires 200 paired prompts for a decisive score.py verdict.", computed: "smoke.md reports kill. The saved score.json reports hold: the kill row is met at 0.0, but only 1 of 200 required pairs is present.", flip: "The smoke report changes the scorer’s overall verdict from HOLD to KILL.", fix: "Correct smoke.md to report HOLD overall and retain the kill row’s met status."}
```