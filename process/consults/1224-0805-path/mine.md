# My view before Codex (2026-12-24 08:03)
1. 6b's local stopping was read on texts dominated by the 32 that close anyway. For texts that never close, forgetting does nothing at the same text. So the free gain needs another text: forgetting changes what is written.
2. Likely: heads that keep old content keep the frame ("thinking block, step list, drafting") and the model starts another check or redraft; with less of it the text moves on to its end. Not loops (0.3 %), new words.
3. Step 12 (text x state) decides. If PATH: compare continuation after the first complete answer: how many times the text returns to it; hazard of returning, not of closing, is the quantity a rule must predict.
4. Consequence for the rule: gradient of log p(close) on forced exact text is the wrong objective by itself; better: the difference of a "finish now" against "check again" choice at finished answers, over representative prompts.
