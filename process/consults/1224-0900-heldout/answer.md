## E-0194 — Blind design

**Run a disagreement pair.** The decisive question is whether forgetting helps because a head remembers for a long time or because what it remembers actively opposes closing. Find heads where those explanations recommend different widths.

### 1. Build two unseen plans

Freeze the predictor using the 48 random texts before running either plan. Keep the 32 selected texts for diagnosis only.

Start from HX1017. Allow each head only widths already measured for it. Preserve the exact byte count and the number of heads at each width, preferably within each layer.

Define two scores.

- **A, directed forgetting.** Maximise the sum of E over heads, averaged over the random texts.
- **B, slow forgetting.** Maximise the sum of natural memory lifetime rank times measured fractional loss of old content per write. Give the longest-lived heads the strongest forgetting. Use the published ranking if available.

Match residual exposure between A and B. Match total residual energy, its distribution across layers, and its sum within the sensitive 84 heads separately. Target differences below 5% in each aggregate, tightening where feasible. Keep both near HX1017’s residual exposure. Matching matters because we have evidence that residuals hurt but insufficient evidence for a reliable conversion into closing points.

First find each score’s attainable maximum under these constraints. Then jointly select two plans retaining at least 95% of their respective attainable improvement over the feasible median, maximising disagreement between the two rankings. Require both score differences to survive resampling the calibration texts where applicable. Publish the assignments, scores and matching errors before evaluation.

If the scores cannot substantially disagree under matching, report that limitation. A nearly identical pair cannot distinguish the explanations.

### 2. Forecast and decision

My primary forecast is **A closes more often than B by at least five percentage points** on the original 16,384-token task. Five points is a prospective threshold for a useful effect. E has not earned a numerical conversion into probability.

Use identical prompts and paired seeds. Bootstrap by prompt, keeping both seeds together.

- Confirm the directional prediction if the paired 95% interval lies above zero. Require a measured gain of at least five points for practical success.
- Refute the direction if the interval lies below zero. An upper bound below five points rules out the proposed useful gain.
- Otherwise report the remaining uncertainty.

Also preregister the predicted direction on identical first-answer prefixes with 1,024 free tokens. Agreement there strengthens the proposed mechanism. A full-run win alone leaves room for changes in how answers are reached.

### 3. Protect correctness

Score **correct answers delivered before the cap per attempted problem**, counting unfinished attempts as failures. Require A to improve this over B and establish noninferiority to HX1017 within a prespecified three-point margin using paired confidence bounds. Report wrong closures, first-answer correctness and revisions separately. If the sample cannot establish the guardrail, withhold the recommendation.

### 4. If only one pair is affordable

Run A and B with the real codec. Spend the available contrast on heads where E predicts that forgetting **hurts** despite long memory, exchanging their widths with shorter-lived heads where forgetting helps. That reversal is the sharpest test of what HX1017 gets right.