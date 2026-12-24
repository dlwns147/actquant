```text
VERDICT: GO — Selective recurrent forgetting already shortens reasoning, but whether switching it off at </think> preserves required answer structure while retaining those savings remains unmeasured; size unknown.

The proposed intervention selects recurrent heads, multiplies their old state by 0.95 per thinking write, and removes that extra decay starting at the closing token. Its two behavioral predictions are fewer redundant checks and fewer malformed answers than continuous forgetting. The added decay has a 13.5-write half-life. Removing it cannot restore information already lost.

Closest evidence

Hong & Jang, Beyond Loop Escape (Dec 2026)
https://arxiv.org/html/2612.19633v1
§II: “Only tokens before the end-of-thinking marker are scanned.” This boundary governs loop detection. Their four-head weight edit persists. §VI-B reduces short-loop formation from 48% to 16%. §VI-E implicates reduced head-output magnitude, challenging a purely memory-based explanation.

Qin & Shao, Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/html/2612.29580v1
Appendix E, Table 16: “fp32, slowest 10% shortened | 30.2 | −10.7 | [−13.3, −8.2] | 65.8 | +7.5 | [5.1, 9.8] | 0.87”
Qwen3.5-9B already saves 13% of tokens and gains 7.5 accuracy points. No answer-phase switch or separate structural evaluation.

Mia & Amini, Forget Faster, Think Shorter (Nov 2026)
https://arxiv.org/html/2611.40077v1
§4.3: “The edit shortened thinking for all three models, by 11.7%, 17.2% and 18.6%”. Global checkpoint edit. Among finished 2B responses accuracy fell from 97.6% to 94.1%, leaving the cause unresolved.

Inside DeltaNet Hybrids (Dec 2026, unreviewed)
https://github.com/Jeevash23/inside-deltanet-hybrids
README, finding 3: “Within the layer that matters most, one or two heads carry it.” Shortening recurrent memory disrupts punctuation conventions. This establishes a plausible formatting risk on prose.

What Attention Recalls and Recurrence Controls (Sep 2026)
https://arxiv.org/html/2609.04434v1
Table 1: “Lang. follow | 0.97 | 0.70 | 0.01”. Full, recurrent-only and KV-only Qwen3.5-4B respectively. Split-prefill establishes instruction dependence without testing reasoning-time decay.

Decision

Hybrid-model operators already have effective static interventions. First compare Hong–Jang Horizon, Qin–Shao slow-head shortening, unchanged generation, and identical 0.95 decay with and without the switch. Branch identical prefixes at </think>. Measure schema compliance, answer correctness, semantic rechecking, total tokens and peak KV bytes. Recurrent tensor allocation itself stays fixed. A negligible structural benefit would justify stopping.

File IDs (listing only unless discussed above or marked opened)

github:Jeevash23/inside-deltanet-hybrids | part | imposed decay and formatting dependence
arXiv:2611.40077 | part | continuous global forgetting
arXiv:2612.29580 | part | selected-head shortening
arXiv:2609.04434 | part | recurrence carries response policy
2026.findings-emnlp.2061 | part | same split-prefill study
arXiv:2609.03633 | part | opened, biases injected exit-token attention during answering
arXiv:2611.12127 | part | opened, repairs rounding-induced excess thinking
arXiv:2611.21946 | part | detects costly continued reasoning
arXiv:2610.19934 | part | restores stopping after pruning
arXiv:2606.00206 | part | correct answers precede further reasoning
arXiv:2612.12491 | part | anticipates completion through answer probes
arXiv:2612.12635 | part | imposes thinking budgets
arXiv:2611.37751 | part | protects termination-sensitive experts
arXiv:2604.10044 | part | removes repetitive KV spans
arXiv:2601.05693 | part | identifies semantic reasoning loops
arXiv:2512.12895 | part | distinguishes loop mechanisms
arXiv:2609.38802 | part | suppresses repetition through residual coordinates
arXiv:2606.02011 | part | rescues low-bit loops
arXiv:2606.02011v2 | part | same recovery study
arXiv:2510.08525 | part | selects full-history attention heads
arXiv:2510.01290 | part | thought-dependent KV precision
arXiv:2512.07993 | part | skips redundant sentence KV
arXiv:2610.20641 | part | compresses completed reasoning blocks
arXiv:2608.30386 | different | decay guides checkpoint storage
arXiv:2608.27513 | different | decay guides state precision
arXiv:2612.12939 | different | memory horizon guides channel pruning
arXiv:2605.22791 | part | separates erasure and writing
arXiv:2605.22791v2 | part | same architectural mechanism
arXiv:2609.33477 | different | forgetting enables prefix replay
arXiv:2609.33093 | different | recall localization
arXiv:2612.21548 | different | trains recurrent retrieval
arXiv:2612.20573 | different | isolates recurrent recall
arXiv:2612.01267 | different | characterizes hybrid layer roles
rStation:kv_cache_pareto_frontier/6 | part | measures answer-opening format sensitivity

All five closest sources opened. No inaccessible source was used as full-text evidence.
```