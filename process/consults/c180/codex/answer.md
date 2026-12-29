## A. Noise

Yes, approximately. With \(p=.565\), \(N=400\), and \(\sigma_L=.45\), the null standard error is

\[
\sqrt{p(1-p)}\,\sigma_L/\sqrt N=.0112.
\]

A signal of .00091 gives .081 standard deviations and requires approximately 240,000 texts for two. The approximation assumes similar conditional second moments of \(L\) for finishes and failures. Measure the actual variance of \((F-p)L\). For sets, include cross-head covariance. Dividing the observed gain by 162 also assumes additivity, which remains untested.

## B. What I would estimate

Treat the complete token prefix as the state. Let \(Q_D(x,y)\) be the baseline probability of finishing by deadline \(D\) after appending \(y\). The exact finite-plan gain is

\[
G_D(c)=E_{x_{0:T}\sim c}\sum_{t<T}\sum_y
[p_c(y|x_t)-p_0(y|x_t)]Q_D(x_t,y).
\]

Both models reconstruct their own memories on that prefix. This telescopes exactly, including persistent errors and second-order effects. Baseline prefixes instead give a local approximation.

Fit a cross-validated vocabulary-output critic from baseline free generations, supervising the sampled token with eventual completion at multiple deadlines. Unsampled tokens rely on generalization. Predicting remaining length accurately does not establish accuracy of differences between sibling tokens.

For screening, differentiate the summed expression once on baseline trajectories, freezing the critic. Contract each write gradient with each candidate codec residual, including refitted scales and the FP8 delay. Accumulate by head, width and write interval.

For trajectory contributions \(Z_i\), estimated variance is

\[
\frac{\sum_i(Z_i-\bar Z)^2}{N(N-1)}.
\]

No guaranteed 9,000-fold reduction exists. Critic error contributes systematic bias proportional to its inner product with the probability change. First derivatives miss zero-mean quadratic damage. Validate shortlisted groups with actual finite codecs and free generation.

Cost for 3,072 scores is one forward/backward replay plus four residual evaluations per write, shared across heads, plus critic fitting. At 400 × 9,000 tokens that is 3.6 million replay tokens. GPU-hours cannot be inferred from the supplied plan timing. Independent .4-hour evaluations would cost 1,229 GPU-hours.

## C. Cause

My hypothesis is that repeated writes weaken persistent trajectories that sustain extended reasoning, including productive reasoning. Moderate compression moves finishes across 8K that would otherwise finish before 16K. Strong compression also destroys useful puzzle memory. The 16K result supports this account without identifying it uniquely.

The score must predict the **entire completion-time distribution**, conditional on prompt and schedule. Mean tokens saved cannot predict deadline crossings.

## D. Search

Maximize predicted completion probability subject to actual bytes at every prefix. Search joint schedules of KV and state width changes, including immediate cuts, by beam search with exact memory accounting. Reprice surviving schedules on their own generations. The marginal value of another byte is the difference between optimized completion probabilities at neighboring capacities. No hand weight enters.

There is a fundamental limitation. Completion alone cannot distinguish an efficient answer from premature surrender. The reported 97% conditional accuracy needs checking across aggressive schedules.

## E. Prior work

[Expected Policy Gradients](https://arxiv.org/abs/1706.05374) integrates over actions. [How Much Is Left?](https://arxiv.org/abs/2607.05316) probes remaining length. [RateQuant](https://arxiv.org/abs/2605.06675) allocates cache bits by distortion. Our contribution would be signed, deadline-dependent valuation of repeated codec writes and joint scheduling under a growing cache.

## F. Kill test

Recorded sampled-token log-probs alone cannot evaluate the vocabulary sum. First fit the critic on independent baseline generations. Replay the ten development arms and eight untouched sets, retaining full logits transiently. Predict completion differences at every observable deadline. Compare against free-text completion fractions.

I would require positive held-out rank correlation on both tasks, at least .75 pooled across the eight sets, and correct XG–XN and XW puzzle directions. These are experimental rejection criteria, not controller parameters.

My forecast is failure at individual-head ranking and possible success for groups. I would stop individual pricing now and search randomized groups stratified by measured retention and codec drift, using paired free-generation completion curves as the final score.