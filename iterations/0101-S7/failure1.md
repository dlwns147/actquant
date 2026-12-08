# Run failure (round 1): crash

executor: Fixed the bf16 logit ties (float32 A/B logits); the one-item rerun has all 8 contrasts distinct, but the readability gate, full run and analysis were 

```
No failed job log. The executor's report says: Fixed the bf16 logit ties (float32 A/B logits); the one-item rerun has all 8 contrasts distinct, but the readability gate, full run and analysis were not run, so no prediction is measured.
```
