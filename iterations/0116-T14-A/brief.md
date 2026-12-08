**What changed.** Nothing new was learned about redundant evidence: the one test we ran (E-0027, a pilot with a second copy of the answer in a 16K prompt) failed its audit and could not measure what it was meant to.

**Question.** When the answer appears twice in a long prompt, does the ranking of two equal-memory compressed models change: one that compresses mainly the K/V cache, one that compresses mainly the weights?

**Result.** No answer. The K/V-compressed model scored 0 exact matches on all 30 items in every condition, so a reversal was impossible to measure. The uncompressed model scored only 0.31 to 0.37 because its verbose answers defeat the exact-match parser. The weight-compressed model rose from 0.23 to 0.53 with two copies, but that is 30 items, unaudited and read through a suspect scorer, so we do not use it.

**Why we think so.** The raw numbers from an unaudited pilot; the run failed its audit, and the PI accepted the failure.

**What would prove it wrong.** Reading the raw uncompressed-model answers and finding that most are plainly wrong, not just verbose, would change our reading of the scorer problem.

**Disagreements.** None. This is a single-author stage with no second reviewer yet.

**Next.** We propose parking this thread (about 0 GPU-hours). It is a diagnostic of benchmark behaviour, not a new search metric or method, which is the charter goal. A redesign would need a stated metric or method that the answer changes.

_Written by claude (owner, no review this stage)._
