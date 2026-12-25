Read draft1.md: a mathematical model meant to give ONE score for bits of the KV cache and of the recurrent state (GatedDeltaNet) of a hybrid model. Be a hostile reviewer and a helper.
1. Check every derivation step (1 to 7). Name each false or unjustified step and give the corrected formula. Give a short proof or a counterexample.
2. Is point 4 a correct description of what a squared per-snapshot gradient cost drops? When is it still right?
3. What should G (the sensitivity) be, given that average next-token loss, both by gradient and measured by finite change, ordered plans wrongly? Derive a choice from what an ANSWER needs, not from one symptom such as 'does not stop'. No benchmark accuracy inside, no plain KL / JSD as the cost.
4. Which part would be new against the listed work, and which is not? Say so if nothing is.
5. The one cheapest experiment that would kill the model, with a threshold.
At most 700 words.
